"""bot.batches' summary line. Run: python -m tests.test_batches"""
from bot.batches import summary_line


def test_a_batch_line_has_its_record_and_the_hunters_counts():
    rows = [{"result": "win", "deck": "guarded-giant-v14-finish"}, {"result": "loss", "deck": "guarded-giant-v14-finish"},
            {"result": "win", "deck": "guarded-giant-v14-finish"}]
    report = "3 matches since x: 3 incidents\n\n== elixir leak: 2 in 2 matches\n  a\n\n== refused tap: 1 in 1 matches\n"
    line = summary_line("2026-10-03 16:30", rows, report)
    assert line == "2026-10-03 16:30  guarded-giant-v14-finish 2-1  hunter: elixir leak 2, refused tap 1", line
    assert summary_line("t", [], "0 incidents").endswith("-  hunter: none")
    two = rows + [{"result": "win", "deck": "guarded-giant-v13-finish"}]  # alternating arms: each its own record
    assert summary_line("t", two, "").startswith("t  guarded-giant-v13-finish 1-0, guarded-giant-v14-finish 2-1"),         summary_line("t", two, "")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
