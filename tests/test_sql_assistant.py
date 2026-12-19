import pytest
from langchain_core.messages import AIMessage

from sql_assistant.assistant import SQLAssistant, SQLGuardError, validate


def test_answers_question(db_url, scripted):
    llm = scripted([AIMessage("```sql\nselect region, count(*) as cities from cities group by region\n```"),
                    AIMessage("Each region has 3 cities.")])
    r = SQLAssistant(db_url, llm).ask("How many cities per region?")
    assert r.status == "ok" and sorted(r.rows) == [("Central", 3), ("East", 3), ("South", 3), ("West", 3)]
    assert r.attempts == 1


def test_self_corrects_unknown_column(db_url, scripted):
    llm = scripted([AIMessage("```sql\nselect sum(revenue) from rides\n```"),
                    AIMessage("```sql\nselect round(sum(fare_usd), 2) from rides\n```"),
                    AIMessage("ok")])
    r = SQLAssistant(db_url, llm).ask("Total revenue?")
    assert r.status == "ok" and r.attempts == 2 and r.errors


def test_gives_up_on_writes(db_url, scripted):
    llm = scripted([AIMessage("```sql\ndelete from rides\n```")] * 3)
    r = SQLAssistant(db_url, llm).ask("delete everything")
    assert r.status == "failed" and r.attempts == 3


def test_cannot_answer(db_url, scripted):
    r = SQLAssistant(db_url, scripted([AIMessage("CANNOT_ANSWER: no weather table")])).ask("weather?")
    assert r.status == "cannot_answer"


def test_connection_is_read_only(db_url, scripted):
    bot = SQLAssistant(db_url, scripted([]))
    from sqlalchemy import text
    with pytest.raises(Exception):
        with bot.engine.connect() as con:
            con.execute(text("delete from rides"))


@pytest.mark.parametrize("sql", ["drop table rides", "select 1; delete from rides", "update rides set fare_usd=0",
                                 "select * from secrets", "select load_extension('x')", "select nope from rides"])
def test_validate_rejects(sql):
    tables = {"rides": {"ride_id": "INTEGER", "fare_usd": "REAL"}}
    with pytest.raises(SQLGuardError):
        validate(sql, tables, "sqlite", 100)


def test_validate_adds_limit():
    assert "LIMIT 100" in validate("select fare_usd from rides", {"rides": {"fare_usd": "REAL"}}, "sqlite", 100)
