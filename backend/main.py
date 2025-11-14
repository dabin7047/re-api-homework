import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import pipeline

# fastapi 앱 생성
app = FastAPI(title="Sentiment Translator")

# CORS 설정 : 리액트 개발 서버(3000포트)에서 호출 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers={"*"},
)

# 요청 바디 스키마
class ReviewRequest(BaseModel):
    text: str # 영어 리뷰 텍스트


# 허깅페이스 파이프라인
# 영어 -> 한국어 번역 모델
translator = pipeline(
    "translation",
    model="facebook/m2m100_418M",
    tokenizer="facebook/m2m100_418M",
    src_lang="en",
    tgt_lang="ko"
)

# 감정 분석 모델 (여러 언어 지원되는 버전)
sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    tokenizer="cardiffnlp/twitter-roberta-base-sentiment-latest",
)

@app.post("/analyze")
def analyze_rewview(request: ReviewRequest):
    """
    1) 영어 리뷰를 한국어로 번역
    2) 번역된 한국어 문장으로 감성 분석
    3) 결과를 JSON으로 반환
    """
    english_text = request.text

    # 1. en -> ko 번역
    translated = translator(english_text)[0]["translation_text"]

    # 2. 번역된 문장으로 감성 분석
    senti_result = sentiment_analyzer(translated)[0]
    label = senti_result["label"]
    score = float(senti_result["score"])

    # 3. 프론트에 보낼 응답
    return {
        "original_text": english_text,
        "translated_text": translated,
        "sentiment_label": label,
        "sentiment_score": score,
    }

# uvicorn으로 직접 실행할 때 사용
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
