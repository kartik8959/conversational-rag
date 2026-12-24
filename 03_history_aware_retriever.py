
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain_core.messages import (
    HumanMessage,
    AIMessage
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

load_dotenv()

texts = [
    "Nova X2 Pro: Battery 5000 mAh. Price Rs.24999.",
    "PixelMax S5: Battery 6000 mAh. Price Rs.19999.",
    "ElitePhone Z9: Battery 4500 mAh. Price Rs.34999."
]

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = InMemoryVectorStore.from_texts(
    texts=texts,
    embedding=embeddings
)
retriever = vector_store.as_retriever(
    search_kwargs={"k": 1}
)

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Rewrite the latest question as a standalone
    search query using conversation history.

    Preserve its meaning.
    Do not answer the question.

    if the Question is already standalone, return it unchanged.
    """),
    MessagesPlaceholder("history"),
    ("human", "{question}")
])

rewrite_chain = (
    rewrite_prompt
    | llm
    | StrOutputParser()
)

def get_search_query(data):
    if not data["history"]:
        return data["question"]

    query = rewrite_chain.invoke(data)
    print("Rewritten Question:", query)
    return query

history_aware_retriever = (
    RunnableLambda(get_search_query)
    | retriever
)

history = [
    HumanMessage(content="Tell me about Nova X2 Pro."),
    AIMessage(content="Nova X2 Pro is priced at Rs.24999.")
]

question = "What is the price of Nova X2 Pro?"

print("Original Question:", question)

print("\nNORMAL RETRIEVER:")
normal_docs = retriever.invoke(question)

for doc in normal_docs:
    print(doc.page_content)

print("\nHISTORY-AWARE RETRIEVER:")
results = history_aware_retriever.invoke({
    "history": history,
    "question": question
})

for doc in results:
    print(doc.page_content)


