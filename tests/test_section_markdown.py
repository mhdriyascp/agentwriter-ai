import pytest
from langchain_core.messages import AIMessage

from llm import section_markdown


@pytest.mark.parametrize("content", [
    "  ## Heading\n\nBody  ",
    [
        {"type": "reasoning", "reasoning": "Internal notes"},
        {"type": "text", "text": "  ## Heading\n"},
        {"type": "text", "text": "\nBody  "},
    ],
])
def test_section_markdown_preserves_article_text(content):
    assert section_markdown(AIMessage(content=content)) == "## Heading\n\nBody"


def test_section_markdown_rejects_empty_section():
    with pytest.raises(ValueError, match="returned no text"):
        section_markdown(AIMessage(content=[]))
