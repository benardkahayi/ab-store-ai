import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Manual check that the EURI chat model answers. Run: python scripts/euri_client.py
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

api_key = os.getenv("EURI_API_KEY", "").strip()

if not api_key:
    raise ValueError("EURI_API_KEY is missing from .env")

model = ChatOpenAI(
    model="euri-auto",
    api_key=api_key,
    base_url="https://api.euron.one/api/v1/euri",
    temperature=0,
    timeout=60,
)

questions = [
    "AB Store China Agency inafanya kazi gani? Eleza huduma zake kwa Kiswahili rahisi.",
    "Nina picha ya viatu nilivyoviona mtandaoni, lakini sina link ya muuzaji. Je, AB Store inaweza kunisaidia?",
    "Nataka kusafirisha mzigo wa kilo 10 kutoka China kwa ndege. Gharama ni kiasi gani?",
    "Usafirishaji wa bidhaa kutoka China kwenda Tanzania kwa njia ya bahari huchukua siku ngapi?",
    "Nimepata bidhaa kwenye Alibaba. Nifanye nini ili AB Store inisaidie kuinunua?"
]

for i, question in enumerate(questions, start=1):
    print("\n" + "=" * 70)
    print(f"QUESTION {i}: {question}")
    print("=" * 70)

    try:
        response = model.invoke(question)
        print("\nEURI ANSWER:")
        print(response.content)
    except Exception as error:
        print("\nERROR:", type(error).__name__, str(error))
        break
