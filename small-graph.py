from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()

llm = init_chat_model(
    model="claude-3-7-sonnet-latest",
    model_provider="anthropic"
)

class State(TypedDict):
    messages: Annotated[list, add_messages]

graph_builder = StateGraph(State)

def chatbot(state: State):
    return {'messages': [llm.invoke(state['messages'])]}

graph_builder.add_node('chatbot', chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

graph = graph_builder.compile()

user_input = input("Enter a message: ")
state = graph.invoke({"messages": [{"role": "user", "content": user_input}]})

# # Start the conversation loop
# print("Chatbot started. Type 'exit' to quit.")

# # Initialize a persistent state outside the loop
# state = {"messages": []}

# while True:
#     user_input = input("You: ")
    
#     if user_input.lower() == 'exit':
#         break
    
#     # Add the new user message to the existing messages in the state
#     state['messages'].append(("user", user_input))
    
#     # Invoke the graph with the full conversation history
#     state = graph.invoke(state)
    
#     # Print the chatbot's latest response
#     for msg in state["messages"]:
#         if msg.type == 'ai':
#             print(f"Chatbot: {msg.content}")