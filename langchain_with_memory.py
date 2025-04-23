from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_openai import ChatOpenAI
from langchain.prompts import (
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    AIMessagePromptTemplate,
    ChatPromptTemplate,
    MessagesPlaceholder,
)

system_msg = SystemMessagePromptTemplate.from_template("you are an assistant")
user_msg = HumanMessagePromptTemplate.from_template("tell me about {user_query}")
history_msg = MessagesPlaceholder(variable_name="history")
llm = ChatOpenAI(model="gpt-4o-mini")

prompt = ChatPromptTemplate.from_messages([system_msg, history_msg, user_msg])
chain = prompt | llm
sessions_history = {}


def get_session_history(session_id):
    if session_id not in sessions_history:
        sessions_history[session_id] = InMemoryChatMessageHistory()
    return sessions_history[session_id]


chain_with_memory = RunnableWithMessageHistory(
    chain,
    history_messages_key="history",
    input_messages_key="user_query",
    get_session_history=get_session_history,
)

print(
    chain_with_memory.invoke(
        {"user_query": "hi my name is Leah"}, config={"session_id": 1}
    ).content
)

print(
    chain_with_memory.invoke(
        {"user_query": "I am a data scientist"}, config={"session_id": 1}
    ).content
)

print(
    chain_with_memory.invoke(
        {"user_query": "what is my name?"}, config={"session_id": 1}
    ).content
)
