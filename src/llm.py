import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def llm_cagir(istem, sema, sistem, model, deneme_sayisi=8):
    """LLM'e istek gönderir, cevabı şemaya göre doğrular. Geçici hatalarda tekrar dener."""
    bekleme = 5
    for deneme in range(1, deneme_sayisi + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=istem,
                config={
                    "system_instruction": sistem,
                    "temperature": 0,
                    "response_mime_type": "application/json",
                    "response_json_schema": sema.model_json_schema(),
                },
            )
            return sema.model_validate_json(response.text)
        except Exception as e:
            if isinstance(e, errors.ClientError) and e.code != 429:
                raise
            hata = getattr(e, "code", type(e).__name__)
            print(f"  [{hata}] {bekleme} sn bekleniyor... (deneme {deneme}/{deneme_sayisi})")
            time.sleep(bekleme)
            bekleme = min(bekleme * 2, 60)
    raise RuntimeError(f"{deneme_sayisi} denemede de cevap alınamadı")