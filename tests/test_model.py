import sys
from types import SimpleNamespace

from src import model


def test_load_hugging_face_components_uses_configured_model(monkeypatch):
    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, model_name):
            assert model_name == model.MODEL_NAME
            return "model"

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, model_name):
            assert model_name == model.MODEL_NAME
            return "tokenizer"

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModelForCausalLM=FakeAutoModel,
            AutoTokenizer=FakeAutoTokenizer,
        ),
    )

    assert model._load_hugging_face_components() == ("model", "tokenizer")


def test_load_model_initializes_cached_components(monkeypatch):
    class FakeTokenizer:
        pass

    class FakeModel:
        pass

    monkeypatch.setattr(model, "_model", None)
    monkeypatch.setattr(model, "_tokenizer", None)

    load_count = 0

    def fake_load_components():
        nonlocal load_count
        load_count += 1
        return FakeModel(), FakeTokenizer()

    monkeypatch.setattr(
        model,
        "_load_hugging_face_components",
        fake_load_components,
        raising=False,
    )

    result = model.load_model()

    assert result is not None
    assert model._model is result
    assert model._tokenizer is not None
    assert model.load_model() is result
    assert load_count == 1


def test_predict_returns_text(monkeypatch):
    class FakeTokenizer:
        def __call__(self, text, return_tensors):
            assert text == "hello"
            assert return_tensors == "pt"
            return {"input_ids": [[1]]}

        def decode(self, tokens, skip_special_tokens):
            assert tokens == [1, 2]
            assert skip_special_tokens is True
            return "generated answer"

    class FakeModel:
        def generate(self, **inputs):
            assert inputs == {
                "input_ids": [[1]],
                "max_new_tokens": model.MAX_NEW_TOKENS,
            }
            return [[1, 2]]

    monkeypatch.setattr(model, "_model", FakeModel())
    monkeypatch.setattr(model, "_tokenizer", FakeTokenizer())

    assert model.predict("hello") == "generated answer"
