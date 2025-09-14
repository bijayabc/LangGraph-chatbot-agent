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

class MessageClassifier(BaseModel):
    # ... says that a value must be provided
    message_type: Literal["emotional", "logical"] = Field(
        ...,
        description='Classify if the message requires an emotional (therapist) or logical response.'
    )

class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_type: str | None

def classify_message(state: State):
    last_message = state['messages'][-1]
    classifier_llm = llm.with_structured_output(MessageClassifier)
    result = classifier_llm.invoke([
        {
            "role": "system",
            "content": """Classify the user message as either:
            - 'emotional': if it asks for emotional support, therapy, deals with feelings, or personal problems
            - 'logical': if it asks for facts, information, logical analysis, or practical solutions
            """
        },
        {
            'role': 'user',
            'content': last_message.content
        }
    ])
    return {'message_type': result.message_type}

def router(state: State):
    message_type = state.get('message_type', 'logical')
    
    if message_type == 'emotional':
        return {'next': 'therapist'}
    
    return {'next': 'logical'}

def logical_agent(state: State):
    last_message = state['messages'][-1]
    messages = [
        {
            'role': 'system',
            'content': """You are a purely logical assistant. Focus only on facts and information.
                Provide clear, concise answers based on logic and evidence.
                Do not address emotions or provide emotional support.
                Be direct and straightforward in your responses."""
        },
        {
            'role': 'user',
            'content': last_message.content
        }
    ]
    output = llm.invoke(messages)
    return {'messages': [{'role': 'assistant', 'content': output.content}]}

def therapist_agent(state: State):
    last_message = state['messages'][-1]
    messages = [
        {
            'role': 'system',
            'content': """You are a compassionate therapist. Focus on the emotional aspects of the user's message.
                Show empathy, validate their feelings, and help them process their emotions.
                Ask thoughtful questions to help them explore their feelings more deeply.
                Avoid giving logical solutions unless explicitly asked."""
        },
        {
            'role': 'user',
            'content': last_message.content
        }
    ]
    output = llm.invoke(messages)
    return {'messages': [{'role': 'assistant', 'content': output.content}]}

graph_builder = StateGraph(State)

graph_builder.add_node('classifier', classify_message)
graph_builder.add_node('router', router)
graph_builder.add_node('logical', logical_agent)
graph_builder.add_node('emotional', therapist_agent)

graph_builder.add_edge(START, 'classifier')
graph_builder.add_edge('classifier', 'router')

# path: The callable that determines the next node or nodes
graph_builder.add_conditional_edges(
    'router',
    path=lambda state: state.get('next'),
    path_map={'therapist': 'emotional', 'logical': 'logical'}
)

graph_builder.add_edge('logical', END)
graph_builder.add_edge('emotional', END)


graph = graph_builder.compile()

def run_chatbot():
    state = State({'messages': [], 'message_type':None})

    while True:
        user_input = input('Enter "exit" to exit. \nEnter message: ')
        if user_input.lower() == 'exit':
            print('Bye')
            break

        state['messages'] = state.get('messages', []) + [
            {
                'role': 'user',
                'content': user_input
            }
        ]
        state = graph.invoke(state)

        if state.get('messages') and len(state['messages']) > 0:
            last_message = state['messages'][-1]
            print(f'Assistant used {state['message_type']} approach: \n{last_message}')
            print()

run_chatbot()