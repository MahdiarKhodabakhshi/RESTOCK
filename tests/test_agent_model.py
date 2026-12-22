import httpx
import pytest

from restock.agent.model import ModelError, Student

REPLY = {"choices": [{"message": {"role": "assistant", "content": "{ shop { name } }"}}]}


def student_dropping(drops: int, calls: list[httpx.Request], **options) -> Student:
    """A student whose server drops the first ``drops`` requests without answering."""

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) <= drops:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return httpx.Response(200, json=REPLY)

    return Student(["http://student.test/v1"], transport=httpx.MockTransport(handler), **options)


def test_a_request_dropped_without_a_response_is_sent_again():
    calls: list[httpx.Request] = []
    student = student_dropping(1, calls)

    reply = student.complete("name of the shop")

    assert reply["content"] == "{ shop { name } }"
    assert len(calls) == 2


def test_a_server_that_keeps_dropping_requests_is_an_error():
    calls: list[httpx.Request] = []
    student = student_dropping(10, calls, retries=2)

    with pytest.raises(ModelError, match="student.test"):
        student.complete("name of the shop")

    assert len(calls) == 3


def test_an_error_status_is_not_retried():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(500, text="out of memory")

    student = Student(["http://student.test/v1"], transport=httpx.MockTransport(handler))

    with pytest.raises(ModelError):
        student.complete("name of the shop")

    assert len(calls) == 1
