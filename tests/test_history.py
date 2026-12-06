from app.history import keep_last_turns


def conversation(turns):
    messages = [{"role": "assistant", "content": "greeting"}]
    for i in range(turns):
        messages.append({"role": "user", "content": f"q{i}"})
        messages.append({"role": "assistant", "content": f"a{i}"})
    return messages


def test_short_history_is_unchanged():
    assert keep_last_turns(conversation(6), 6) == conversation(6)


def test_long_history_keeps_only_the_last_turns():
    kept = keep_last_turns(conversation(9), 6)
    assert [m["content"] for m in kept if m["role"] == "user"] == ["q3", "q4", "q5", "q6", "q7", "q8"]
    assert kept[0] == {"role": "user", "content": "q3"}
    assert kept[-1] == {"role": "assistant", "content": "a8"}
