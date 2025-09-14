# LangGraph AI Agent

An intelligent chatbot that automatically routes user messages to specialized agents based on message classification.

## Features

- **Smart Message Classification**: Automatically detects whether a message requires emotional support or logical assistance
- **Dual Agent System**: Routes to either a logical assistant or empathetic therapist
- **LangGraph Workflow**: Built using LangGraph for complex conversation flows
- **Claude Integration**: Powered by Claude 3.7 Sonnet via Anthropic

## How It Works

1. User sends a message
2. Message classifier determines if it's emotional or logical
3. Router directs to appropriate agent:
   - **Logical Agent**: Provides factual, evidence-based responses
   - **Therapist Agent**: Offers empathetic emotional support

## Files

- `main.py`: Full implementation with message classification and routing
- `small-graph.py`: Simple chatbot example

## Setup

1. Install dependencies: `uv sync`
2. Set up your Anthropic API key in `.env`
3. Run: `python main.py`

Type "exit" to quit the conversation.
