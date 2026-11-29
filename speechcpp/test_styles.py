"""Tests of the tag parser: python3 -m unittest test_styles (in speechcpp/)."""

import unittest

from styles import StyleConfig, TagState, parse_tags


def config() -> StyleConfig:
    return StyleConfig(voices=["ono_anna"], default_voice="ono_anna", language="de", timezone="Europe/Berlin",
                       styles={"ruhig": "Calm.", "freundlich": "Friendly."},
                       tag_voices=["aiden", "ono_anna", "uncle_fu"])


class VoiceTags(unittest.TestCase):
    def test_a_voice_tag_changes_the_voice_from_there_on(self):
        runs, state = parse_tags(config(), "Hallo. [voice:aiden] Ich bin Aiden.", TagState())
        self.assertEqual(runs, [(None, None, "Hallo."), ("aiden", None, "Ich bin Aiden.")])
        self.assertEqual(state, TagState("aiden", None))

    def test_stimme_case_and_spaces(self):
        runs, _ = parse_tags(config(), "[Stimme: Uncle Fu] Na?", TagState())
        self.assertEqual(runs, [("uncle_fu", None, "Na?")])

    def test_voice_and_styles_combine(self):
        runs, _ = parse_tags(config(), "[ruhig][voice:aiden][freundlich] Gute Nacht.", TagState())
        self.assertEqual(runs, [("aiden", "Calm. Friendly.", "Gute Nacht.")])

    def test_back_to_the_response_voice(self):
        for tag in ("[voice:normal]", "[/voice]", "[stimme:standard]"):
            runs, state = parse_tags(config(), f"[voice:aiden] Eins. {tag} Zwei.", TagState())
            self.assertEqual(runs, [("aiden", None, "Eins."), (None, None, "Zwei.")], tag)
            self.assertIsNone(state.voice)

    def test_a_style_reset_keeps_the_voice(self):
        runs, _ = parse_tags(config(), "[voice:aiden][ruhig] Eins. [normal] Zwei.", TagState())
        self.assertEqual(runs, [("aiden", "Calm.", "Eins."), ("aiden", None, "Zwei.")])

    def test_an_unknown_voice_is_dropped_and_never_spoken(self):
        with self.assertLogs("styles", "INFO") as logs:
            runs, state = parse_tags(config(), "[voice:alan] Hallo.", TagState())
        self.assertEqual(runs, [(None, None, "Hallo.")])
        self.assertIsNone(state.voice)
        self.assertIn("no voice 'alan'", logs.output[0])

    def test_the_voice_carries_over_to_the_next_sentence_of_a_stream(self):
        _, state = parse_tags(config(), "[voice:aiden] Eins.", TagState())
        runs, _ = parse_tags(config(), "Zwei.", state)
        self.assertEqual(runs, [("aiden", None, "Zwei.")])


if __name__ == "__main__":
    unittest.main()
