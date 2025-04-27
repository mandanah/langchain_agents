from langchain_core.tools import tool
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")
ChatPromptTemplate.from_messages(
    [
        ("system", "you are a helpful assistant"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{user_query}"),
        ("placeholder", "{scratchpad}"),
    ]
)


@tool
def add(x: int, y: int) -> int:
    """
    Adds two numbers together.
    Args:
        x (int): The first number.
        y (int): The second number.
    Returns:
        int: The sum of x and y.
    """
    return x + y


@tool(name_or_callable="subtract")
def subtract(x: int, y: int) -> int:
    """
    Subtracts two numbers.
    Args:
        x (int): The first number.
        y (int): The second number.
    Returns:
        int: The difference of x and y.
    """
    return x - y


print("add tool args_schema:", add.args_schema.model_json_schema())
print("*" * 10)
print("subtract tool:", subtract)
print(subtract.func(1, 2))

##### Tool Name Mapping #####
tools = [add, subtract]
func_name_map = {tool.name: tool.func for tool in tools}
print(func_name_map)
