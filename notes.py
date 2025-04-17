def calculator(question: str) -> str:
    return str(eval(question))


print(calculator("1+3*10"))
