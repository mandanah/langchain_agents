from langchain_openai import ChatOpenAI
import os

# you don't need to do anything just setting the langchain details
# , api-key and endpoint is enough to start tracing  you coud check
# model input and output from code below in https://smith.langchain.com/

# os.environ["LANGCHAIN_PROJECT"] = "langsmith_basics"
# llm = ChatOpenAI(temperature=0.1)
# llm.invoke("hello, this is intro to langsmith")


# you could trace other parts of the code and custome functions as well
from langsmith import traceable
from datetime import datetime
import random


@traceable(name="test_function")
def get_time(c):
    # c = random.random()
    if c < 0.5:
        now = datetime.now()
        return now.strftime("%H:%M:%S")
    else:
        raise ValueError("custome valeu error for langsmith")


get_time(0.1)
