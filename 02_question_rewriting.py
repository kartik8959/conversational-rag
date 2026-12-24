
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain_core.messages import (
    HumanMessage,
    AIMessage
)
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

history = [
    HumanMessage(content="What is the price of Nova X2 Pro?"),
    AIMessage(content="Nova X2 Pro costs Rs.24999.")
]

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Given the conversation history and the latest
    question, rewrite the question so that it can
    be understood independently.

    Preserve the original meaning and conditions.
    Do not answer the question.
    Do not invent information.
    If it is already standalone, return it unchanged.
    """),
    MessagesPlaceholder("history"),
    ("human", "{question}")
])

rewrite_chain = (
    rewrite_prompt
    | llm
    | StrOutputParser()
)

questions = [
    "What about its battery?",
    "Does it have 256 GB storage?",
    "Compare it with PixelMax S5.",
    "What is Python?"
]

for question in questions:
    standalone_question = rewrite_chain.invoke({
        "history": history,
        "question": question
    })

    print("Original Question:", question)
    print("Standalone Question:", standalone_question)
    print("-" * 50)
