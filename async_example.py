# print(chain.invoke(4))
############## RunnableParallel & RunnablePassthrough##################
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableSerializable, ConfigurableField
import asyncio
import json

llm = ChatOpenAI(
    model="gpt-4o-mini", temperature=0.2, streaming=True
).configurable_fields(
    callbacks=ConfigurableField(
        id="callbacks",
        name="callbacks",
        description="a list of callbacks to use for streaming ",
    )
)


@tool
def add_numbers(a, b):
    """
    Adds two numbers together.
    Args:
        a (int): The first number.
        b (int): The second number.
    Returns:
        int: The sum of a and b and
    """
    return a + b


@tool
def subtract_numbers(a, b):
    """
    Subtracts two numbers.
    Args:
        a (int): The first number.
        b (int): The second number.
    Returns:
        int: The difference of a and b.
    """
    return a - b


@tool
def multiply_numbers(a, b):
    """
    Multiplies two numbers.
    Args:
        a (int): The first number.
        b (int): The second number.
    Returns:
        int: The product of a and b.
    """
    return a * b


@tool
def divide_numbers(a, b):
    """
    Divides two numbers.
    Args:
        a (int): The first number.
        b (int): The second number.
    Returns:
        float: The quotient of a and b.
    """
    return a / b


@tool
def format_output(answer: str, tools_used: list[str]):
    """
    Use this instruction to format output. Returns the final answer in string format. also include a list of tools used
        answer (str): The final answer.
    Returns:
        str: The final answer.
    """
    return {"answer": answer, "tools_used": tools_used}


prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "you are a helpful assistant"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{user_query}"),
        MessagesPlaceholder(variable_name="scratchpad"),
    ]
)

tools = [add_numbers, subtract_numbers, multiply_numbers, divide_numbers, format_output]
agent: RunnableSerializable = (
    {
        "user_query": lambda x: x["input"],
        "history": lambda x: x["chat_history"],
        "scratchpad": lambda x: x.get("scratchpad", []),
    }
    | prompt
    | llm.bind_tools(tools=tools, tool_choice="any")
)
name_to_tool = {tool.name: tool.func for tool in tools}


class CustomAgentExecutor:
    def __init__(self, max_iterations: int = 5):
        self.agent: RunnableSerializable = (
            {
                "user_query": lambda x: x["input"],
                "history": lambda x: x["chat_history"],
                "scratchpad": lambda x: x.get("scratchpad", []),
            }
            | prompt
            | llm.bind_tools(tools=tools, tool_choice="any")
        )
        self.chat_history = []
        self.max_iterations = max_iterations

    def invoke(self, input: str):
        count = 0
        agent_scratchpad = []
        while count < self.max_iterations:
            count += 1
            response = self.agent.invoke(
                {
                    "input": input,
                    "chat_history": self.chat_history,
                    "scratchpad": agent_scratchpad,
                }
            )
            if response.tool_calls[0]["name"] == "format_output":
                break
            agent_scratchpad.append(response)
            tool_out = name_to_tool[response.tool_calls[0]["name"]](
                **response.tool_calls[0]["args"]
            )
            step = f"tool {response.tool_calls[0]['name']}, returned: {tool_out} "
            print(step)
            agent_scratchpad.append(
                {
                    "role": "tool",
                    "content": step,
                    "tool_call_id": response.tool_calls[0]["id"],
                }
            )
        if response.tool_calls[0]["name"] != "format_output":
            print("max iterations reached")

        final_answer = response.tool_calls[0]["args"]
        json_final_answer = json.dumps(final_answer)
        self.chat_history.extend(
            [HumanMessage(content=input), AIMessage(content=json_final_answer)]
        )
        return final_answer


agent_executor = CustomAgentExecutor()
# print(agent_executor.invoke(input="what is 1 plus 2?"))


from langchain_core.callbacks.base import AsyncCallbackHandler
import asyncio


class QueCallbackHandler(AsyncCallbackHandler):
    "call back handler that queues the output of the model"

    def __init__(self, queue: asyncio.Queue):
        self.queue = queue
        self.final_answer_seen = False

    async def __aiter__(self):
        while True:
            if self.queue.empty():
                await asyncio.sleep(0.1)
                continue
            token_or_done = self.queue.get()
            if token_or_done == "<<DONE>>":
                return
            if token_or_done:
                yield token_or_done

    async def on_llm_new_token(self, *args, **kwargs):
        "add new token to the queue"
        chunk = kwargs.get("chunk")
        if chunk:
            if tool_calls := chunk.message.additional_kwargs.get("tool_calls"):
                # print("tool_calls: ", tool_calls)
                if tool_calls[0]["function"]["name"] == "format_output":
                    self.final_answer_seen = True
        self.queue.put_nowait(kwargs.get("chunk"))
        return

    async def on_llm_end(self, *args, **kwargs):
        "add None to the queue to show that the model has finished"
        if self.final_answer_seen:
            self.queue.put_nowait("<<DONE>>")
        else:
            self.queue.put_nowait("<<STEP END>>")
        return


queue = asyncio.Queue()
streamer = QueCallbackHandler(queue)


async def stream(query: str):
    response = agent.with_config(
        callbacks=[streamer],
    )
    async for token in response.astream(
        {
            "input": query,
            "chat_history": [],
            "scratchpad": [],
        }
    ):
        print(token.content, flush=True)


async def main():
    await stream("what is 1 plus 2?")


asyncio.run(main())
