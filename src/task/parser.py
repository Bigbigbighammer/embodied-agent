import re
from src.common.schemas import TaskSpec
from src.common.logger import setup_logger

logger = setup_logger("parser")

# Regex patterns for task type detection
NAVIGATION_PATTERNS = [
    r"go\s+to\s+the\s+",
    r"find\s+the\s+",
    r"navigate\s+to\s+the\s+",
    r"move\s+(to|near)\s+the\s+",
    r"walk\s+to\s+the\s+",
    r"go\s+to\s+",  # without "the"
    r"find\s+",
]

INTERACTION_PATTERNS = {
    r"open\s+the\s+": "open",
    r"open\s+": "open",
    r"pick\s+up\s+the\s+": "pickup",
    r"pick\s+up\s+": "pickup",
    r"grab\s+the\s+": "pickup",
    r"toggle\s+(on\s+)?the\s+": "toggle",
    r"turn\s+on\s+the\s+": "toggle",
    r"switch\s+(on\s+)?the\s+": "toggle",
}


class TaskParser:
    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def parse(self, instruction: str) -> TaskSpec:
        """Parse natural language instruction into TaskSpec.
        Uses LLM if available, otherwise regex fallback."""
        instruction = instruction.strip()

        if self.llm_client is not None:
            try:
                return self._parse_with_llm(instruction)
            except Exception as e:
                logger.warning(f"LLM parsing failed: {e}, falling back to regex")

        return self._parse_with_regex(instruction)

    def _parse_with_regex(self, instruction: str) -> TaskSpec:
        instruction_lower = instruction.lower()

        # Check interaction patterns first (more specific)
        for pattern, action in INTERACTION_PATTERNS.items():
            if re.search(pattern, instruction_lower):
                target = self._extract_target(instruction, pattern)
                return TaskSpec(
                    instruction=instruction,
                    task_type="interaction",
                    target_object=target,
                    target_attributes=[],
                    interact_action=action
                )

        # Check navigation patterns
        for pattern in NAVIGATION_PATTERNS:
            if re.search(pattern, instruction_lower):
                target = self._extract_target(instruction, pattern)
                return TaskSpec(
                    instruction=instruction,
                    task_type="navigation",
                    target_object=target,
                    target_attributes=[],
                    interact_action=None
                )

        # Default: assume navigation, last noun as target
        words = instruction.split()
        target = words[-1].lower() if words else "unknown"
        logger.warning(f"Could not parse instruction: '{instruction}', defaulting to navigation/{target}")
        return TaskSpec(
            instruction=instruction,
            task_type="navigation",
            target_object=target,
            target_attributes=[],
            interact_action=None
        )

    def _extract_target(self, instruction: str, pattern: str) -> str:
        """Extract target object name from instruction after removing the verb pattern."""
        # Remove the matched pattern, extract remaining words
        remaining = re.sub(pattern, "", instruction, count=1, flags=re.IGNORECASE).strip()

        # Remove common adjectives/articles and get the object noun
        words = remaining.split()
        # Filter out common adjectives for now (simple approach)
        nouns = []
        skip_words = {"the", "a", "an", "my", "that", "this"}

        for w in words:
            if w.lower() in skip_words:
                continue
            # Simple heuristic: last word(s) is the noun
            nouns.append(w.lower())

        if not nouns:
            return remaining.lower()

        # Return last word as object, preceding words as attributes
        return nouns[-1]

    def _parse_with_llm(self, instruction: str) -> TaskSpec:
        """Parse using LLM (placeholder for future implementation)"""
        raise NotImplementedError("LLM parsing not yet implemented")
