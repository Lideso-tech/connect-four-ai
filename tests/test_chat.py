import itertools

import numpy as np
import pytest

from connect_four.bitboard import BitBoard
from connect_four.chat.bot import ChatBot
from connect_four.chat.char_rnn import CharRNN, train_char_rnn
from connect_four.chat.corpus import build_corpus
from connect_four.chat.data import load_intent_examples, load_templates
from connect_four.chat.intents import IntentClassifier, featurize
from connect_four.chat.templates import EVENTS, TemplateEngine, classify_swing
from connect_four.game import DRAW

BANNED = ("idiot", "stupid", "moron", "kill", "retard", "trottel", "vollidiot", "sex")


@pytest.mark.parametrize("language", ["de", "en"])
def test_templates_cover_every_event(language):
    templates = load_templates(language)
    for event in EVENTS:
        assert len(templates[event]) >= 3
    assert "other" in templates["intent_replies"]


@pytest.mark.parametrize("language", ["de", "en"])
def test_trash_talk_stays_friendly(language):
    templates = load_templates(language)
    lines = [line for event in EVENTS for line in templates[event]]
    for replies in templates["intent_replies"].values():
        lines.extend(replies)
    for line in lines:
        assert not any(word in line.lower() for word in BANNED), line


def test_template_engine_avoids_immediate_repeats():
    engine = TemplateEngine("en", seed=1)
    picks = [engine.line("taunt") for _ in range(30)]
    assert all(a != b for a, b in itertools.pairwise(picks))


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (0.0, 0.95, "ai_winning"),
        (0.0, -0.95, "ai_losing"),
        (-0.5, 0.5, "comeback"),
        (0.0, 0.05, "close_game"),
        (0.4, 0.5, None),
    ],
)
def test_classify_swing(before, after, expected):
    assert classify_swing(before, after) == expected


def test_featurize_is_fixed_size():
    assert featurize("Hallo du!").shape == featurize("a much longer sentence here").shape


def test_intent_classifier_learns_small_dataset():
    examples = load_intent_examples("en")
    classifier = IntentClassifier.train(examples, epochs=25, seed=0)
    assert classifier.accuracy(examples) > 0.7
    intent, confidence = classifier.predict("hello there")
    assert intent == "greeting" and 0 <= confidence <= 1


def test_char_rnn_trains_and_roundtrips(tmp_path):
    text = "H: hi\nA: hallo du\n" * 40
    path = tmp_path / "rnn.npz"
    model = train_char_rnn(text, path, steps=60, hidden=32, verbose=False)
    loaded = CharRNN.load(path)
    sample = loaded.generate("H: hi\nA:", length=20, rng=np.random.default_rng(0))
    assert isinstance(sample, str)
    for a, b in zip(model.parameters(), loaded.parameters(), strict=True):
        assert np.allclose(a, b)


def test_char_rnn_gradients_match_numeric():
    model = CharRNN("abc\n", hidden=6, seed=0)
    inputs = model.encode("abca")[None]
    targets = model.encode("bcab")[None]
    hidden = np.zeros((1, model.hidden))
    _, gradients, _ = model.loss_and_gradients(inputs, targets, hidden)
    parameter = model.parameters()[0]
    index = (0, 0)
    original = parameter[index]
    parameter[index] = original + 1e-5
    plus, _, _ = model.loss_and_gradients(inputs, targets, hidden)
    parameter[index] = original - 1e-5
    minus, _, _ = model.loss_and_gradients(inputs, targets, hidden)
    parameter[index] = original
    assert abs((plus - minus) / 2e-5 - gradients[0][index]) < 1e-4


@pytest.mark.parametrize("language", ["de", "en"])
def test_corpus_has_thousands_of_lines(language):
    lines = build_corpus(language, dialogues=300, monologues=100)
    assert len(lines) >= 300
    assert any(line.startswith("H:") for line in lines)


@pytest.mark.parametrize("mode", ["template", "intent", "rnn"])
def test_chat_bot_replies(mode):
    bot = ChatBot.create("de", mode, seed=0)
    assert bot.greeting()
    assert isinstance(bot.reply("du bist so schlecht"), str)
    assert bot.on_game_end(DRAW, 2)
    assert bot.on_game_end(None, 2) is None
    board = BitBoard.from_moves([3])
    reaction = bot.on_move(board, 2, 0.0, 0.99)
    assert reaction is None or isinstance(reaction, str)


def test_generated_text_must_use_known_words():
    bot = ChatBot("en", "rnn", seed=0, vocabulary={"you", "lose"})
    assert bot.is_clean("you lose")
    assert not bot.is_clean("you xqzt")


@pytest.mark.parametrize("language", ["de", "en"])
def test_ai_corpus_lines_stay_friendly(language):
    from connect_four.chat.data import corpus_path

    path = corpus_path(language)
    if not path.exists():
        pytest.skip("corpus not generated")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("H:"):
            assert not any(word in line.lower().split() for word in BANNED), line
