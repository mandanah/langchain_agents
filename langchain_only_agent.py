from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_core.runnables.base import RunnableSerializable
from langchain_core.tools import tool


######################### Define Tools ################################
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


@tool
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


tools = [add, subtract]
######################### Define Prompts ################################


prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "you are a helpful assistant"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{user_query}"),
        MessagesPlaceholder(
            variable_name="scratchpad"
        ),  # any tool call generation from llm that's woudl be a system message and espnses from tool would be returned as tool messages?
    ]
)

######################### Define Agent ################################
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
agent: RunnableSerializable = (
    {
        "user_query": lambda x: x["input"],
        "history": lambda x: x["chat_history"],
        "scratchpad": lambda x: x.get("scratchpad", []),
    }  # input to agent runnable
    | prompt
    | llm.bind_tools(
        tools=tools, tool_choice="auto"
    )  # if you set tool_choice to auto, it will automatically choose the tool based on the input if it is any it will force the tool to be used so the content will be empty in the response
)
tool_call = agent.invoke({"input": "what is 1 plus 2?", "chat_history": []})
print("*" * 10)
# print(f"response: {tool_call}\n")
# print("*" * 10)
# print(f"tool call: {tool_call.tool_calls}")
print(tool_call.additional_kwargs["tool_calls"])


######################### Execute Functions ################################
too_name_to_func = {tool.name: tool.func for tool in tools}
print(too_name_to_func)
tool_exec = too_name_to_func[tool_call.tool_calls[0]["name"]](
    **tool_call.tool_calls[0]["args"]
)
print("executing tool calling ", tool_exec)


########################### Final Response ################################
from langchain_core.messages import ToolMessage

tool_msg = ToolMessage(content=tool_exec, tool_call_id=tool_call.tool_calls[0]["id"])
print(tool_msg, "\n\n")
output = agent.invoke(
    {
        "input": "what is 1 plus 2?",
        "chat_history": [],
        "scratchpad": [tool_call, tool_msg],
    }
)
print(output)

###NOTES: or you could keep the tool_choice when binding tools to llm as any (means required) and defone another tool to fromat the final response, see example below
"""
# @tool
# def final_response(answer:str, tools_used:list[str])->str:
#     '
#     Returns the final response.
#     Args:
#         answer (str): The answer to the question.
#         tools_used (list[str]): The tools used to get the answer.
#     Returns:
#         str: The final response.
#     '
#     return f"The answer is {answer}. The tools used are {tools_used}
"""
print("!!!!" * 100)
print(
    agent.invoke(
        {
            "input": "what question I asked you?",
            "chat_history": [],
        }
    )
)
