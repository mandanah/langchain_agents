# from langchain.agents import (
#     AgentExecutor,
#     AgentType,
# )
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent

# from langchain_community.llms.openai import OpenAI
from langchain.tools import Tool, tool
import os
from pydantic import BaseModel, field_validator

from langchain_openai import ChatOpenAI

api_key = os.getenv("OPENAI_KEY")


class WeatherInput(BaseModel):
    city: str
    state: str

    @field_validator("city", "state", mode="before")
    def to_lower_case(cls, v):
        if isinstance(v, str):
            return v.lower()
        return v


def add_numbers(text: str) -> float:
    try:
        list_of_numbers = map(float, text.split(","))
    except ValueError:
        raise ValueError("input must be comma seperated numbers")

    return sum(list_of_numbers)


@tool("tool2", args_schema=WeatherInput)
def get_weather(city: str, state: str):
    """
    Returns the weather for a given city and state. Only Chicago, Illinois and Miami, California are supported.

    Args:
        city (str): The name of the city. Example: "Miami"
        state (str): The state

    """
    if (str.lower(city) == "chicago") and (str.lower(state) == "illinois"):
        return "cold as usuall"
    elif (str.lower(city) == "miami") and (str.lower(state) == "california"):
        return "heavenly"
    else:
        return "Sorry, I don't have data for that city. Please specify either Chicago or Miami."


tool1 = Tool(name="add", func=add_numbers, description="add all provided numbers")
# tool2 = Tool(
#     name="weather_app",
#     func=get_weather,
#     description="function gets two parameters a city and a state, given information it jokingly provides a response",
# )
# llm = OpenAI(temperature=0)
history = []
llm = ChatOpenAI(model="gpt-4o")

agent_executor = create_react_agent(llm, [tool1, get_weather])
user_input_1 = HumanMessage(content="how is the weather in chicago in state california")
history.append(user_input_1)
response = agent_executor.invoke({"messages": history})
final_answer = next(
    (
        msg.content
        for msg in response["messages"][::-1]
        if isinstance(msg, AIMessage) and msg.content
    ),
    None,
)
history.append(AIMessage(content=final_answer))
user_input_2 = HumanMessage(content="oops I meant  chicago illinois")
history.append(user_input_2)
response = agent_executor.invoke({"messages": history})
final_answer = next(
    (
        msg.content
        for msg in response["messages"][::-1]
        if isinstance(msg, AIMessage) and msg.content
    ),
    None,
)
print(
    "last AI msg",
    final_answer,
    "*" * 10,
    "\n",
)
# print("complete response: ", response["messages"])
