import pytest
from fastapi.testclient import TestClient

from assistant.server import create_app
from assistant.tools import safe_eval, unsafe_url

from .conftest import answer, tool_call

HANDBOOK = ("On-call\n\nEach on-call shift lasts one week and starts on Monday at 10:00 IST.\n\n"
            "Leave\n\nEvery team member has 24 days of paid leave a year.")


def test_answers_from_the_documents_with_sources(make_assistant, docs):
    docs.add_text("Team handbook", HANDBOOK)
    bot, router = make_assistant([answer("A shift lasts one week [1].")])
    out = bot.ask("How long is an on-call shift?")
    assert out["answer"].startswith("A shift lasts one week") and out["sources"][0]["title"] == "Team handbook"
    system = router.calls[0]["messages"][0]["content"]
    assert "one week" in system  # the retrieved passage is in the context the model got


def test_tools_run_and_their_results_reach_the_model(make_assistant):
    bot, router = make_assistant([tool_call("calculate", {"expression": "24 * 3"}), answer("72 days.")])
    out = bot.ask("How many leave days do three people have?")
    assert out["steps"][0]["tool"] == "calculate" and "72" in out["steps"][0]["result"]
    assert router.calls[1]["messages"][-1]["content"] == "24 * 3 = 72"


def test_an_outside_action_waits_for_allow(make_assistant, monkeypatch):
    import assistant.tools as tools
    sent = []
    monkeypatch.setattr(tools, "unsafe_url", lambda url: None)
    monkeypatch.setattr(tools, "_send_webhook", lambda args, ctx: sent.append(args) or "sent")
    bot, _ = make_assistant([tool_call("send_webhook", {"url": "https://hooks.example.com/x", "message": "hi"}),
                             answer("Waiting for your permission.")])
    bot.tools.tools["send_webhook"].run = tools._send_webhook
    out = bot.ask("Post 'hi' to our webhook")
    assert sent == [] and out["actions"][0]["tool"] == "send_webhook"  # nothing sent on the model's say-so
    assert "To: https://hooks.example.com/x" in out["actions"][0]["preview"]
    action = out["actions"][0]["id"]
    assert bot.resolve_action(action, allow=True)["status"] == "done" and len(sent) == 1
    assert bot.resolve_action(action, allow=True)["status"] == "error"  # runs once only
    bot2, _ = make_assistant([tool_call("send_webhook", {"url": "https://h.example.com", "message": "x"}), answer("ok")])
    bot2.tools.tools["send_webhook"].run = tools._send_webhook
    denied = bot2.ask("send it")["actions"][0]["id"]
    assert bot2.resolve_action(denied, allow=False)["status"] == "denied"
    assert bot2.resolve_action(denied, allow=True)["status"] == "error" and len(sent) == 1


def test_a_correction_becomes_a_lesson(make_assistant):
    bot, router = make_assistant([answer("Two weeks."), answer("One week.")])
    first = bot.ask("How long is an on-call shift?")
    bot.memory.rate(first["message_id"], -1, "An on-call shift lasts one week, starting Monday 10:00 IST.")
    bot.ask("how long does an on-call shift last")
    assert "starting Monday 10:00 IST" in router.calls[1]["messages"][0]["content"]


def test_safe_tools():
    assert safe_eval("(2 + 3) * 4 ** 2") == 80
    for bad in ("__import__('os')", "open('x')", "2 ** 1000"):
        with pytest.raises(ValueError):
            safe_eval(bad)
    assert unsafe_url("http://127.0.0.1/hook") and unsafe_url("file:///etc/passwd")


def test_the_web_api(make_assistant, docs):
    bot, _ = make_assistant([answer("One week [1].")])
    c = TestClient(create_app(bot))
    assert c.get("/healthz").json() == {"ok": True}
    assert c.post("/api/documents/text", json={"title": "Handbook", "text": HANDBOOK}).json()["passages"] >= 1
    assert c.post("/api/documents/upload", files={"file": ("notes.md", b"# Notes\n\nShifts start Monday.")}).status_code == 200
    r = c.post("/api/chat", json={"message": "How long is a shift?"}).json()
    assert r["answer"] == "One week [1]." and r["conversation_id"]
    assert c.post("/api/feedback", json={"message_id": r["message_id"], "rating": 1}).status_code == 200
    assert len(c.get(f"/api/conversations/{r['conversation_id']}").json()["messages"]) == 2
    assert c.get("/").status_code == 200  # the chat page
    assert c.post("/api/documents/upload", files={"file": ("x.exe", b"MZ")}).status_code == 422


def test_pending_actions_persist_across_restarts(tmp_path):
    from assistant.tools import Tool, Toolbox, ToolContext

    ran = []
    tool = Tool("act", "Do something.", {"type": "object", "properties": {}},
                lambda a, c: ran.append(a) or "done", needs_approval=True)
    db_path = tmp_path / "actions.db"
    box1 = Toolbox([tool], ToolContext(), db_path=db_path)
    staged = box1.call("act", {"x": 1})["action"]
    box2 = Toolbox([tool], ToolContext(), db_path=db_path)  # simulated restart
    assert box2.allow(staged["id"])["status"] == "done" and ran == [{"x": 1}]
    assert box2.allow(staged["id"])["status"] == "error"
