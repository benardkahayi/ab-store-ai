import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(
    model="euri-auto",
    api_key=os.getenv("EURI_API_KEY", ""),
    base_url="https://api.euron.one/api/v1/euri",
    timeout=60,
)

reply = model.invoke("Reply in one short sentence: what is the EURI API?")
print(reply.content)