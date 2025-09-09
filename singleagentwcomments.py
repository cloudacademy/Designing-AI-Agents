from __future__ import annotations
import os, sys, json, re, requests


# ─── TOOL FUNCTION ───────────────────────────────────────────────────────────
def calc(expr: str) -> str:
    """
    Simple math calculator function for agent tool use.

    This function serves as the primary tool that agents can call to perform
    mathematical calculations. It uses Python's eval() with restricted scope
    for safety (empty globals and locals dictionaries).

    Args:
        expr (str): Mathematical expression to evaluate (e.g., "2 + 3 * 4")

    Returns:
        str: String representation of the calculation result or error message

    Security Note: Uses eval() with empty namespace for basic safety, but in
    production systems, consider using a proper math parser like ast.literal_eval
    or a dedicated math library.
    """
    try:
        # eval() with empty dictionaries prevents access to dangerous functions
        return str(eval(expr, {}, {}))
    except Exception as err:
        return f"Error: {err}"


# ─── CHAT BACKEND ───────────────────────────────────────────────────────────
class ChatBackend:
    """
    HTTP client for communicating with chat completion APIs (OpenAI-compatible).

    This class handles all low-level communication with language model APIs,
    supporting both streaming and non-streaming responses. It's designed to work
    with OpenAI API format but can connect to any compatible endpoint (Ollama, etc.).
    """

    def __init__(
        self,
        base_url: str = os.getenv("BASE_URL", "http://localhost:11434"),
        api_key: str | None = os.getenv("OPENAI_API_KEY"),
        model: str = os.getenv("MODEL", "mistral-small3.1:latest"),
        timeout: int = int(os.getenv("TIMEOUT", "300")),
        stream: bool = os.getenv("STREAM", "true").lower() == "true",
    ):
        """
        Initialize the chat backend with configuration from environment variables.

        Args:
            base_url: API endpoint URL (defaults to local Ollama)
            api_key: API authentication key (None for local models)
            model: Model name to use for completions
            timeout: Request timeout in seconds
            stream: Whether to stream responses (real-time output)

        Environment Variables:
            BASE_URL: Override default API endpoint
            OPENAI_API_KEY: API authentication key
            MODEL: Model name (e.g., "gpt-4", "mistral-small3.1:latest")
            TIMEOUT: Request timeout in seconds
            STREAM: "true" or "false" for streaming responses
        """
        self.base_url = base_url.rstrip("/")  # Remove trailing slash for clean URLs
        self.api_key, self.model = api_key, model
        self.timeout, self.stream = timeout, stream
        # Reuse HTTP session for connection pooling and better performance
        self.session = requests.Session()

    def chat(self, messages: list[dict]) -> str:
        """
        Send chat completion request to the language model API.

        This method handles both streaming and non-streaming responses, automatically
        processing the API response format and returning clean text content.

        Args:
            messages: List of message dictionaries with "role" and "content" keys
                     Format: [{"role": "system", "content": "..."}, ...]

        Returns:
            str: Complete response content from the language model

        Raises:
            requests.HTTPError: If API request fails
            requests.Timeout: If request exceeds timeout
        """
        # Prepare HTTP headers for API request
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        # Construct request body following OpenAI API format
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,  # Deterministic responses for consistency
            "stream": self.stream,
        }

        # Handle non-streaming responses (simple request-response)
        if not self.stream:
            r = self.session.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json=body,
                timeout=self.timeout,
            )
            r.raise_for_status()  # Raise exception for HTTP errors
            # Extract content from OpenAI API response format
            return r.json()["choices"][0]["message"]["content"]

        # Handle streaming responses (real-time token output)
        r = self.session.post(
            f"{self.base_url}/v1/chat/completions",
            headers=headers,
            json=body,
            stream=True,  # Enable streaming
            timeout=self.timeout,
        )
        r.raise_for_status()

        # Process streaming response line by line
        tokens: list[str] = []
        for raw in r.iter_lines():
            if not raw:
                continue

            # Remove "data: " prefix from Server-Sent Events format
            if raw.startswith(b"data:"):
                raw = raw[5:].strip()

            # "[DONE]" indicates end of stream
            if raw == b"[DONE]":
                break

            try:
                # Parse JSON chunk and extract content delta
                delta = json.loads(raw)["choices"][0]["delta"]
            except json.JSONDecodeError:
                continue  # Skip malformed JSON lines

            # Extract content from delta and output immediately
            if content := delta.get("content"):
                sys.stdout.write(content)  # Real-time output to console
                sys.stdout.flush()  # Force immediate display
                tokens.append(content)  # Store for final return

        print()  # Add newline after streaming completes
        return "".join(tokens)  # Return complete response


# ─── MESSAGE UTILITY ────────────────────────────────────────────────────────
def msg(role: str, content: str) -> dict:
    """
    Create a properly formatted message dictionary for chat APIs.

    This utility function ensures consistent message formatting throughout
    the application, following OpenAI API message format standards.

    Args:
        role: Message role ("system", "user", "assistant")
        content: Message content text

    Returns:
        dict: Formatted message dictionary {"role": role, "content": content}

    Usage:
        system_msg = msg("system", "You are a helpful assistant")
        user_msg = msg("user", "What is Python?")
        assistant_msg = msg("assistant", "Python is a programming language...")
    """
    return {"role": role, "content": content}


# ─── BASIC AGENT ────────────────────────────────────────────────────────────
class BasicAgent:
    """
    Core agent class with tool use, memory management, and reflection capabilities.

    This class represents a complete AI agent that can:
    - Maintain conversation memory across interactions
    - Use external tools (like calculator) when needed
    - Reflect on its responses and decision-making
    - Clean up internal reasoning from final outputs

    The agent follows a sophisticated interaction pattern:
    1. Receive user input
    2. Generate response (possibly using tools)
    3. Reflect on the interaction quality
    4. Store everything in memory for context
    """

    # Regular expressions for parsing agent responses
    _think_re = re.compile(
        r"<think>.*?</think>", re.I | re.S
    )  # Remove internal reasoning
    _tool_re = re.compile(r"^CALL_TOOL:\s*(.+)", re.I)  # Detect tool usage

    def __init__(self, system_prompt: str, backend: ChatBackend):
        """
        Initialize agent with system prompt and chat backend.

        Args:
            system_prompt: Instructions that define the agent's role and behavior
            backend: ChatBackend instance for API communication

        The system prompt is the first message in memory and persists throughout
        the conversation, establishing the agent's identity and capabilities.
        """
        self.backend = backend
        # Initialize memory with system prompt as the foundation
        self.memory = [msg("system", system_prompt)]

    def _maybe_run_tool(self, reply: str) -> str | None:
        """
        Check if agent response contains tool call and execute if found.

        This method implements the tool-use pattern where agents can request
        external computation by outputting "CALL_TOOL: <expression>".

        Args:
            reply: Agent's response text to check for tool calls

        Returns:
            str | None: Updated response after tool execution, or None if no tool used

        Tool Usage Pattern:
            Agent says: "CALL_TOOL: 2 + 3 * 4"
            System runs: calc("2 + 3 * 4") → "14"
            Agent gets: "[tool result] 14"
            Agent responds: "The answer is 14"
        """
        # Check if response starts with CALL_TOOL pattern
        m = self._tool_re.match(reply.strip())
        if not m:
            return None  # No tool call detected

        # Extract the expression to evaluate
        expr = m.group(1)

        # Execute the tool and get result
        result = calc(expr)

        # Add tool result to memory so agent can see it
        self.memory.append(msg("assistant", f"[tool result] {result}"))

        # Ask agent to generate final response based on tool result
        return self.backend.chat(self.memory)

    def ask(self, user_input: str) -> tuple[str, str]:
        """
        Process user input and return response with reflection.

        This is the main interaction method that orchestrates the complete
        agent response cycle including tool use and self-reflection.

        Args:
            user_input: User's question or request

        Returns:
            tuple[str, str]: (agent_response, agent_reflection)

        Interaction Flow:
            1. Add user input to memory
            2. Get initial agent response
            3. Clean up any <think> tags from response
            4. Check for and execute any tool calls
            5. Store final response in memory
            6. Ask agent to reflect on the interaction
            7. Return both response and reflection
        """
        # Step 1: Add user input to conversation memory
        self.memory.append(msg("user", user_input))

        # Step 2: Get agent's initial response
        reply = self.backend.chat(self.memory)

        # Step 3: Remove internal reasoning tags from response
        # Agents can use <think>...</think> for internal reasoning that users don't see
        reply = self._think_re.sub("", reply).strip()

        # Step 4: Check for tool usage and get updated response if needed
        if tool_resp := self._maybe_run_tool(reply):
            reply = tool_resp.strip()

        # Step 5: Store final response in memory
        self.memory.append(msg("assistant", reply))

        # Step 6: Get agent's reflection on the interaction
        # This helps with learning and provides insight into agent reasoning
        self.memory.append(
            msg(
                "system",
                "Reflect in ONE concise sentence: why did you call or skip the tool, "
                "and would a second agent help?",
            )
        )
        reflection = self.backend.chat(self.memory)
        reflection = self._think_re.sub("", reflection).strip()

        # Step 7: Clean up memory (remove reflection prompt, keep reflection)
        self.memory.pop()  # Remove the reflection prompt
        self.memory.append(msg("assistant", reflection))  # Store the reflection

        # Return both the main response and the agent's reflection
        return reply, reflection


# ─── MAIN DEMO ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    """
    Interactive demo of the BasicAgent with Python tutoring capabilities.

    This demo creates a Python tutor agent that can:
    - Answer programming questions
    - Perform mathematical calculations using tools
    - Reflect on its responses and decision-making
    - Maintain conversation context across multiple questions

    The agent is configured with specific instructions for:
    - Python tutoring focus
    - Tool usage for mathematical expressions
    - Proper exponentiation syntax (** not ^)
    """

    # Initialize chat backend with streaming enabled for real-time response
    backend = ChatBackend(stream=True)

    # Create agent with Python tutor system prompt
    agent = BasicAgent(
        system_prompt=(
            "You are a concise Python tutor.\n"
            "• If a question includes math, reply with\n"
            "  CALL_TOOL: <expression> then I will run the math.\n"
            "• Use ** for exponentiation, not ^"
        ),
        backend=backend,
    )

    # Main interaction loop
    print("💬  Welcome!  Ask me anything.")
    while True:
        try:
            user = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            # Handle Ctrl+C or EOF (Ctrl+D) gracefully
            break

        # Skip empty inputs
        if not user.strip():
            continue

        # Get agent response and reflection
        answer, rationale = agent.ask(user)
        print("\nBot:", answer)
        print("🗒️  Agent's reflection:", rationale)

        # Simple menu for continuing or exiting
        while True:
            choice = input("\n[1] Ask another | [2] Exit  > ").strip()
            if choice == "1":
                break  # Continue to next question
            if choice == "2":
                print("Goodbye!")
                raise SystemExit  # Clean exit
            print("Please enter 1 or 2.")
