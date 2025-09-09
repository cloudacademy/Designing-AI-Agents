from __future__ import annotations
import os, sys

from single_agent import ChatBackend, BasicAgent, msg

# ─── BACKEND CONFIGURATION ──────────────────────────────────────────────────
# Configure separate language model backends for different capabilities
# English backend: Primary language for processing and coordination
backend_en = ChatBackend(
    model=os.getenv("MODEL_EN", "mistral-small3.1:latest"),
    stream=False,  # Non-streaming for cleaner coordination output
)
# Spanish backend: Specialized model for translation tasks
backend_es = ChatBackend(
    model=os.getenv("MODEL_ES", "gemma3:4b"),
    stream=False,  # Non-streaming for consistent translation output
)

# ─── SPECIALIZED AGENT CLASSES ──────────────────────────────────────────────


class WorkerAgent(BasicAgent):
    """
    Core execution agent responsible for Python tutoring and educational content.

    This agent specializes in:
    - Answering Python programming questions
    - Executing mathematical calculations via tools
    - Providing clear educational explanations
    - Maintaining consistent English-only output for downstream translation

    The WorkerAgent inherits tool-use capabilities from BasicAgent, allowing it
    to perform calculations when mathematical expressions are detected in questions.
    """

    def __init__(self):
        super().__init__(
            system_prompt=(
                "You are a concise Python tutor.\n"
                "Answer questions clearly and completely.\n"
                "• If a question includes math, reply with\n"
                "  CALL_TOOL: <expression> then I will run the math.\n"
                "• Use ** for exponentiation, not ^"
            ),
            backend=backend_en,  # Uses English backend for consistent processing
        )

    def process_request(self, user_input: str) -> tuple[str, str]:
        """
        Process user request and return educational response with reflection.

        This method wraps the inherited ask() method to provide a clear
        interface for the coordination system. It maintains the agent's
        memory and tool-use capabilities while integrating with the
        multi-agent workflow.

        Args:
            user_input: User's question or request for Python tutoring

        Returns:
            tuple[str, str]: (educational_response, agent_reflection)
        """
        return self.ask(user_input)


class TranslatorAgent(BasicAgent):
    """
    Specialized translation agent for converting English responses to Spanish.

    This agent focuses exclusively on high-quality translation:
    - Preserves technical terminology and code examples
    - Maintains natural Spanish language flow
    - Handles programming concepts appropriately
    - Provides clean translation output without explanations

    Uses a separate Spanish-optimized backend for better translation quality.
    """

    def __init__(self):
        super().__init__(
            system_prompt=(
                "You are an expert translator.\n"
                "Translate the given text to clear, natural Spanish.\n"
                "Preserve technical terms and formatting.\n"
                "Only provide the translation, no explanations."
            ),
            backend=backend_es,  # Uses Spanish backend for optimal translation
        )

    def translate(self, text: str) -> str:
        """
        Translate English text to natural Spanish.

        This method handles the translation of educational content while
        preserving technical accuracy and readability. It discards the
        reflection from the base ask() method since only the translation
        result is needed for the workflow.

        Args:
            text: English text to translate (typically from WorkerAgent)

        Returns:
            str: Spanish translation of the input text
        """
        translation, _ = self.ask(f"Translate to Spanish:\n\n{text}")
        return translation


class CoordinatorAgent(BasicAgent):
    """
    Decision-making agent that determines workflow routing based on language requirements.

    This agent implements intelligent coordination by:
    - Analyzing user input for Spanish language indicators
    - Detecting explicit translation requests
    - Making binary routing decisions for the workflow
    - Using classification prompt patterns for reliable parsing

    The coordinator uses few-shot prompting and explicit linguistic rules to
    ensure consistent decision-making across varied input formats.
    """

    def __init__(self):
        super().__init__(
            system_prompt=(
                # Role definition and output constraints
                "You are a coordinator that decides if translation is needed.\n"
                "Reply with ONLY 'YES' if the question is written in Spanish OR user requests Spanish.\n"
                "Reply with ONLY 'NO' for English-only requests.\n"
                # Explicit linguistic patterns for Spanish detection
                "Spanish patterns to detect:\n"
                "• Spanish question words: qué, cómo, cuánto, cuál, cuándo, dónde, por qué (any case)\n"
                "• Spanish articles: el, la, los, las, un, una, El, La\n"
                "• Spanish verbs: es, son, está, están\n"
                "• Spanish punctuation: ¿ or ?\n"
                "• Spanish words: diccionario, variable, función, lista, bucle\n"
                "• Accented characters: ñ, á, é, í, ó, ú\n"
                # Few-shot examples for classification training
                "Examples:\n"
                "• '¿Qué es un diccionario?' → YES\n"  # Full Spanish question
                "• 'Explica las variables' → YES\n"  # Spanish command
                "• 'What is a dictionary in Spanish?' → YES\n"  # English request for Spanish
                "• 'What is a dictionary?' → NO"  # Pure English request
            ),
            backend=backend_en,  # Uses English backend for classification logic
        )

    def needs_translation(self, user_input: str) -> bool:
        """
        Determine if the user request requires Spanish translation.

        This method implements a binary classification system that analyzes
        user input against Spanish language patterns and explicit translation
        requests. It uses defensive parsing to handle variable LLM responses.

        Classification Logic:
        - Spanish language detected in input → True
        - Explicit request for Spanish (e.g., "in Spanish") → True
        - Pure English request → False

        Args:
            user_input: User's original question or request

        Returns:
            bool: True if Spanish translation is needed, False otherwise
        """
        # Send classification prompt to coordinator agent
        decision, _ = self.ask(
            f"Does this request need Spanish translation (either requested or question is in Spanish)?\n{user_input}"
        )
        # Defensive parsing: only explicit "YES" returns True
        # This handles verbose responses and ensures conservative classification
        return decision.strip().upper() == "YES"


# ─── MULTI-AGENT COORDINATION SYSTEM ────────────────────────────────────────


def basic_multi_agent_system():
    """
    Main coordination function implementing basic multi-agent workflow.

    This function orchestrates three specialized agents in a sequential workflow:

    WORKFLOW PATTERN: Coordinator → Worker → Translator (conditional)

    1. COORDINATION PHASE:
       - CoordinatorAgent analyzes user input for language requirements
       - Makes binary decision: translation needed or not

    2. EXECUTION PHASE:
       - WorkerAgent processes the educational request
       - Generates English response with tool use if needed
       - Provides reflection on its decision-making process

    3. TRANSLATION PHASE (conditional):
       - If Spanish needed: TranslatorAgent converts response
       - If English only: skip translation step

    ARCHITECTURE PRINCIPLES:
    - Agent Specialization: Each agent has single, well-defined responsibility
    - Sequential Coordination: Clear workflow with defined hand-off points
    - Conditional Branching: Translation only when needed for efficiency
    - Error Handling: Graceful degradation if translation fails
    - User Experience: Clear feedback about system decision-making
    """
    # Initialize all three specialized agents
    coordinator = CoordinatorAgent()  # Language requirement analysis
    worker = WorkerAgent()  # Core Python tutoring functionality
    translator = TranslatorAgent()  # English to Spanish translation

    # User interface and system introduction
    print("🤖 Basic Multi-Agent Python Tutor")
    print("💡 Three-agent coordination with specialization")
    print("🌎 Ask for Spanish by saying 'in Spanish' or write in Spanish")
    print("💬 Welcome! Ask me anything about Python.")

    # Main interaction loop
    while True:
        # Get user input with graceful exit handling
        try:
            user_input = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            break  # Handle Ctrl+C or Ctrl+D gracefully

        # Skip empty inputs to prevent unnecessary processing
        if not user_input.strip():
            continue

        # Visual separation for coordination process
        print("\n" + "=" * 50)
        print("🧠 BASIC MULTI-AGENT COORDINATION")
        print("=" * 50)

        # PHASE 1: COORDINATION - Determine language requirements
        needs_spanish = coordinator.needs_translation(user_input)
        print(f"📋 Coordinator: Translation needed? {'YES' if needs_spanish else 'NO'}")

        # PHASE 2: EXECUTION - Generate educational content
        print(f"\n🐍 Worker: Processing request...")
        result, reflection = worker.process_request(user_input)

        # Display English response (always generated first)
        print(f"✅ English Response:")
        print(f"   {result}")
        print(f"🗒️  Reflection: {reflection}")

        # PHASE 3: TRANSLATION - Convert to Spanish if needed
        if needs_spanish:
            print(f"\n🌎 Translator working...")
            try:
                # Attempt translation of the worker's response
                spanish_answer = translator.translate(result)
                print(f"\n✅ Spanish Response:")
                print(f"Bot (ES): {spanish_answer}")
            except Exception as e:
                # Graceful degradation if translation fails
                print(f"\n❌ Translation failed: {e}")
                print(f"Bot (ES): (Could not translate the response to Spanish.)")

        # Visual completion indicator
        print("\n" + "=" * 50)
        print("🎯 COORDINATION COMPLETE")
        print("=" * 50)

        # Continue or exit menu
        while True:
            choice = input("\n[1] Ask another | [2] Exit  > ").strip()
            if choice == "1":
                break  # Continue to next question
            if choice == "2":
                print("¡Goodbye! ¡Adiós!")
                return  # Clean exit from system
            print("Please enter 1 or 2.")  # Input validation


# ─── MAIN EXECUTION ENTRY POINT ─────────────────────────────────────────────

if __name__ == "__main__":
    """
    Entry point for the basic multi-agent system demonstration.

    This launches the interactive three-agent coordination system,
    allowing users to experience:
    - Intelligent language detection and routing
    - Specialized agent coordination
    - Tool-enhanced Python tutoring
    - Conditional bilingual responses
    """
    basic_multi_agent_system()
