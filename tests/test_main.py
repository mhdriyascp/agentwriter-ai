from fastapi.testclient import TestClient

from app import app, extract_final_markdown


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "workflow": "loaded",
    }


def test_home_page():
    response = client.get("/")

    assert response.status_code == 200
    assert "Writing" in response.text


def test_example_topics_are_available():
    response = client.get("/")

    assert response.status_code == 200
    assert 'data-topic="Compare vector databases for production retrieval systems"' in response.text
    assert 'data-topic="Build an effective CI/CD pipeline for a containerized application"' in response.text


def test_extract_final_markdown_uses_complete_article():
    state = {
        "final": "Blog content with placeholders for images",
        "merged_md": "# Indexing\n\nA complete article.",
    }

    assert extract_final_markdown(state) == "# Indexing\n\nA complete article."
