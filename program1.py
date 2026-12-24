
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

texts = [
    "Nova X2 Pro costs Rs.24999. Battery: 5000 mAh.",
    "PixelMax S5 costs Rs.19999. Battery: 6000 mAh.",
    "ElitePhone Z9 costs Rs.34999. Battery: 4500 mAh."
]

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vector_store = InMemoryVectorStore.from_texts(
    texts=texts,
    embedding=embeddings
)

print(vector_store, "vector_store\n")


retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)


print(retriever, "retriever\n")

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Answer only from the supplied context.
    If the product is unclear, ask for clarification.
    Context: {context}
    """),
    ("human", "{question}")
])

chain = prompt | llm | StrOutputParser()

def ask_question(question):
    docs = retriever.invoke(question)

    context = "\n".join(
        doc.page_content for doc in docs
    )

    print("\nContext retrieved:")
    print(context)

    print('-' * 50)

    print("\nQuestion asked:")
    print(question)

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    return answer

print("User: What is the price of Nova X2 Pro?")
print("AI:", ask_question(
    "What is the price of Nova X2 Pro?"
))

print("\nUser: What about its battery?")
print("AI:", ask_question(
    "What about its battery?"
))