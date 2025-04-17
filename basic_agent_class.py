from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain.tools import tool, Tool
from pydantic import BaseModel, field_validator


class WeatherInput(BaseModel):
    city: str
    state: str

    @field_validator("city", "state", mode="before")
    def lower_case(cls, v):
        if isinstance(v, str):
            return v.lower()
        return v


class AddInput(BaseModel):
    input: str


@tool(args_schema=WeatherInput)
def weather_app(city: str, state: str) -> str:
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


def add_numbers(text: str) -> float:
    "add all provided numbers in a string"
    try:
        return sum(map(float, text.split(",")))
    except ValueError:
        raise ValueError("input must be comma-separated numbers")


add_tool = Tool(
    name="add", func=add_numbers, description="Add all comma-separated numbers."
)


class ChatAgent:
    def __init__(self, tools, model_name):
        self.llm = ChatOpenAI(model=model_name)
        self.history = []
        self.agent = create_react_agent(self.llm, tools)

    def ask(self, user_msg):
        user = HumanMessage(content=user_msg)
        self.history.append(user)
        response = self.agent.invoke({"messages": self.history})
        ai_response_content = self._extract_ai_msg(response)
        if ai_response_content:
            self.history.append(AIMessage(content=ai_response_content))
        return ai_response_content

    @staticmethod
    def _extract_ai_msg(response: dict):
        ai_msg = next(
            (
                msg.content
                for msg in response["messages"][::-1]
                if isinstance(msg, AIMessage) and msg.content
            ),
            None,
        )
        return ai_msg


if __name__ == "__main__":
    agent = ChatAgent(tools=[add_tool, weather_app], model_name="gpt-4o")

    reply1 = agent.ask("how is the weather in chicago in state california")
    print("🤖", reply1)

    reply2 = agent.ask("oops I meant chicago in state illinois")
    print("🤖", reply2)
