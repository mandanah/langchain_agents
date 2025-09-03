from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.tools import Tool, tool
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI, output_parsers
from typing import Literal


class WeatherInput(BaseModel):
    city: str = Field(description="name of city")
    state: str = Field(description="name of state")


class BeverageInput(BaseModel):
    weather: Literal["cold", "hot"]


@tool(
    args_schema=WeatherInput,
    description="given a city and state, it returns the expected weather",
)
def weather_app(city: str, state: str) -> str:
    """
    given a city and state, it returns the expected weather
    """
    if city == "chicago" and state == "illinois":
        return "cold"
    elif city == "miami" and state == "california":
        return "hot"
    else:
        return "there is not enough information, i need more data"


@tool(
    args_schema=BeverageInput,
    description="depends on if the weather is cold or hot it suggests what drink should be ordered",
)
def order_beverage(weather: str) -> str:
    """
    given a weather condition it decides what drink should be ordered
    """
    if weather == "cold":
        return "order a hot tea"
    elif weather == "hot":
        return "order lemonade"
    else:
        return "don't order anything"


class ChatAgent:
    def __init__(self, tools: list, model_name: str, system_message: str):
        self.llm = ChatOpenAI(model=model_name)
        self.agent = create_react_agent(self.llm, tools)
        self.history = [SystemMessage(content=system_message)]

    def ask(self, user_msg):
        self.history.append(HumanMessage(content=user_msg))
        response = self.agent.invoke(input={"messages": self.history})
        ai_response = self.__extract_ai_message(response)
        self.history.append(AIMessage(content=ai_response))
        return ai_response

    @staticmethod
    def __extract_ai_message(response: dict):
        c = next(
            (
                msg.content
                for msg in response["messages"][::-1]
                if isinstance(msg, AIMessage) and msg.content
            ),
            None,
        )
        return c


if __name__ == "__main__":
    system_message = """
    you are a helpful assistant that are helping with a trip planning. 
    Based on where I am going, tell me the weather and based on weather what bevrege should I order. 
    Only use the provided tools."""
    my_agent = ChatAgent(
        model_name="gpt-4o",  # gpt-4o-mini
        tools=[weather_app, order_beverage],
        system_message=system_message,
    )
    use_msg_1 = "how is the weather in chicago, illinois?"
    print("user: ", use_msg_1)
    r1 = my_agent.ask(use_msg_1)
    print("AI: ", r1)
    user_msg_2 = "what drink is best for this weather?"
    print(user_msg_2)
    r2 = my_agent.ask(user_msg_2)
    print("AI: ", r2)
