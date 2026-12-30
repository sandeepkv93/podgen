"""Unit tests for podgen.lexicon pronunciation lexicon support."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

import podgen.lexicon as lexicon_mod
from podgen.exceptions import ConfigurationError
from podgen.lexicon import (
    apply_lexicon,
    load_lexicon_file,
    merge_lexicons,
    normalize_lexicon,
)


class TestNormalizeLexicon:
    def test_none_and_empty_inputs_return_empty_dict(self) -> None:
        assert normalize_lexicon(None) == {}
        assert normalize_lexicon({}) == {}
        assert normalize_lexicon(()) == {}
        assert normalize_lexicon([]) == {}

    def test_preserves_insertion_order_and_strips_whitespace(self) -> None:
        raw = {
            "  TAO  ": "  [T AW1]  ",
            "PostgreSQL": "Postgres",
            "  kubectl": "kube control  ",
            "CAP": "C A P",
        }
        result = normalize_lexicon(raw)
        assert result == {
            "TAO": "[T AW1]",
            "PostgreSQL": "Postgres",
            "kubectl": "kube control",
            "CAP": "C A P",
        }
        assert list(result.keys()) == ["TAO", "PostgreSQL", "kubectl", "CAP"]

    def test_accepts_tuple_of_pairs_list_of_pairs_and_readonly_mapping(self) -> None:
        pairs = (("TAO", "[T AW1]"), ("C++", "C plus plus"), ("200+", "over two hundred"))
        from_tuple = normalize_lexicon(pairs)
        assert list(from_tuple.items()) == list(pairs)

        from_list = normalize_lexicon(list(pairs))
        assert from_list == from_tuple

        proxy = MappingProxyType({"CAP": "C A P", ".NET": "dot net"})
        assert normalize_lexicon(proxy) == {"CAP": "C A P", ".NET": "dot net"}

    def test_duplicate_stripped_keys_keep_last_value(self) -> None:
        result = normalize_lexicon([("TAO", "tao"), ("  TAO  ", "[T AW1]")])
        assert result == {"TAO": "[T AW1]"}

    @pytest.mark.parametrize(
        "bad_key",
        [
            "",
            "   ",
            "\t\n",
            "[TAO]",
            "TAO[1]",
            "TAO]",
            "TA\x00O",
            "\x00",
        ],
    )
    def test_rejects_invalid_string_keys(self, bad_key: str) -> None:
        with pytest.raises(ConfigurationError):
            normalize_lexicon({bad_key: "replacement"})

    @pytest.mark.parametrize("bad_key", [123, None, True, 3.14])
    def test_rejects_non_string_keys(self, bad_key: Any) -> None:
        with pytest.raises(ConfigurationError, match="key must be a string"):
            normalize_lexicon({bad_key: "replacement"})

    @pytest.mark.parametrize("bad_val", ["", "   ", "\t\n", "bad\x00val", "\x00"])
    def test_rejects_invalid_string_values(self, bad_val: str) -> None:
        with pytest.raises(ConfigurationError):
            normalize_lexicon({"TAO": bad_val})

    @pytest.mark.parametrize("bad_val", [123, None, True, ["Postgres"], {"nested": "bad"}])
    def test_rejects_non_string_values(self, bad_val: Any) -> None:
        with pytest.raises(ConfigurationError, match="value for 'TAO' must be a string"):
            normalize_lexicon({"TAO": bad_val})

    @pytest.mark.parametrize(
        "bad_container",
        [
            "TAO",
            b"TAO",
            bytearray(b"TAO"),
            42,
            {"TAO"},
            ["ab"],
            [("only_one",)],
            [("a", "b", "c")],
            [123],
        ],
    )
    def test_rejects_invalid_container_shapes(self, bad_container: Any) -> None:
        with pytest.raises(ConfigurationError):
            normalize_lexicon(bad_container)


class TestLoadLexiconFile:
    def test_loads_flat_and_wrapped_yaml_and_yml(self, tmp_path: Path) -> None:
        flat_yaml = tmp_path / "flat.yaml"
        flat_yaml.write_text(
            'TAO: "[T AW1]"\nPostgreSQL: Postgres\n"C++": C plus plus\n',
            encoding="utf-8",
        )
        loaded_flat = load_lexicon_file(flat_yaml)
        assert loaded_flat == {
            "TAO": "[T AW1]",
            "PostgreSQL": "Postgres",
            "C++": "C plus plus",
        }
        assert list(loaded_flat.keys()) == ["TAO", "PostgreSQL", "C++"]

        wrapped_yml = tmp_path / "wrapped.yml"
        wrapped_yml.write_text(
            "pronunciations:\n"
            '  CAP: "C A P"\n'
            '  kubectl: "kube control"\n'
            '  "200+": "over two hundred"\n',
            encoding="utf-8",
        )
        loaded_wrapped = load_lexicon_file(str(wrapped_yml))
        assert loaded_wrapped == {
            "CAP": "C A P",
            "kubectl": "kube control",
            "200+": "over two hundred",
        }

    def test_loads_flat_and_wrapped_json_with_utf8_bom(self, tmp_path: Path) -> None:
        flat_json = tmp_path / "flat.json"
        flat_json.write_text(
            json.dumps({"PostgreSQL": "Postgres", ".NET": "dot net"}),
            encoding="utf-8-sig",
        )
        assert load_lexicon_file(flat_json) == {"PostgreSQL": "Postgres", ".NET": "dot net"}

        wrapped_json = tmp_path / "wrapped.json"
        wrapped_json.write_text(
            json.dumps({"pronunciations": {"TAO": "[T AW1]", "CAP": "C A P"}}),
            encoding="utf-8-sig",
        )
        assert load_lexicon_file(wrapped_json) == {"TAO": "[T AW1]", "CAP": "C A P"}

    def test_flat_term_literally_named_pronunciations_works(self, tmp_path: Path) -> None:
        path = tmp_path / "literal.yaml"
        path.write_text("pronunciations: pruh nun see ay shunz\n", encoding="utf-8")
        assert load_lexicon_file(path) == {"pronunciations": "pruh nun see ay shunz"}

    def test_empty_yaml_and_empty_wrapper_return_empty_dict(self, tmp_path: Path) -> None:
        empty_yaml = tmp_path / "empty.yaml"
        empty_yaml.write_text("", encoding="utf-8")
        assert load_lexicon_file(empty_yaml) == {}

        comments_yaml = tmp_path / "comments.yml"
        comments_yaml.write_text("# Just a comment\n# Nothing here\n", encoding="utf-8")
        assert load_lexicon_file(comments_yaml) == {}

        empty_wrapped = tmp_path / "empty_wrapped.json"
        empty_wrapped.write_text('{"pronunciations": {}}', encoding="utf-8")
        assert load_lexicon_file(empty_wrapped) == {}

    def test_missing_file_directory_and_nul_path_raise_configuration_error(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ConfigurationError, match="not found"):
            load_lexicon_file(tmp_path / "missing.yaml")

        with pytest.raises(ConfigurationError, match="not found"):
            load_lexicon_file(tmp_path)

        with pytest.raises(ConfigurationError, match="Invalid lexicon file path"):
            load_lexicon_file("bad\x00path.yaml")

    def test_bad_extension_and_invalid_utf8_raise_configuration_error(self, tmp_path: Path) -> None:
        bad_ext = tmp_path / "lexicon.toml"
        bad_ext.write_text('TAO = "[T AW1]"\n', encoding="utf-8")
        with pytest.raises(ConfigurationError, match="Unsupported"):
            load_lexicon_file(bad_ext)

        bad_utf8 = tmp_path / "bad_bytes.yaml"
        bad_utf8.write_bytes(b"\xff\xfe\x00\x80")
        with pytest.raises(ConfigurationError, match="UTF-8"):
            load_lexicon_file(bad_utf8)

    def test_malformed_yaml_and_json_raise_configuration_error(self, tmp_path: Path) -> None:
        bad_yaml = tmp_path / "broken.yaml"
        bad_yaml.write_text("TAO: [unclosed\n", encoding="utf-8")
        with pytest.raises(ConfigurationError, match="Failed to parse YAML"):
            load_lexicon_file(bad_yaml)

        bad_json = tmp_path / "broken.json"
        bad_json.write_text('{"TAO": ', encoding="utf-8")
        with pytest.raises(ConfigurationError, match="Failed to parse JSON"):
            load_lexicon_file(bad_json)

    @pytest.mark.parametrize(
        ("filename", "content"),
        [
            ("list.yaml", "- TAO\n- CAP\n"),
            ("scalar.yaml", "just a string\n"),
            ("array.json", '["TAO", "CAP"]'),
            ("null.json", "null"),
            ("bad_val.yaml", "TAO: 123\n"),
            ("bad_key.yaml", "200: two hundred\n"),
            ("bracket_key.yaml", '"[TAO]": "[T AW1]"\n'),
            ("bad_wrapper.json", '{"pronunciations": ["TAO"]}'),
            ("null_wrapper.json", '{"pronunciations": null}'),
        ],
    )
    def test_invalid_structure_and_types_raise_configuration_error(
        self, tmp_path: Path, filename: str, content: str
    ) -> None:
        file_path = tmp_path / filename
        file_path.write_text(content, encoding="utf-8")
        with pytest.raises(ConfigurationError):
            load_lexicon_file(file_path)


class TestMergeLexicons:
    def test_empty_and_none_merges(self) -> None:
        assert merge_lexicons() == {}
        assert merge_lexicons(None, None) == {}
        assert merge_lexicons(None, {}, ()) == {}

    def test_later_lexicons_override_earlier_without_mutating_inputs(self) -> None:
        base = {"TAO": "tao", "PostgreSQL": "Postgres"}
        mid = (("TAO", "[T AW1]"), ("CAP", "C A P"))
        override = {"  CAP  ": "cap theorem", "kubectl": "kube control"}

        merged = merge_lexicons(base, None, mid, override)
        assert merged == {
            "TAO": "[T AW1]",
            "PostgreSQL": "Postgres",
            "CAP": "cap theorem",
            "kubectl": "kube control",
        }
        assert list(merged.keys()) == ["TAO", "PostgreSQL", "CAP", "kubectl"]
        assert base == {"TAO": "tao", "PostgreSQL": "Postgres"}

    def test_merge_validates_entries(self) -> None:
        with pytest.raises(ConfigurationError):
            merge_lexicons({"TAO": "[T AW1]"}, {"[BAD]": "nope"})


class TestApplyLexicon:
    def test_empty_text_or_empty_lexicon_returns_unchanged(self) -> None:
        assert apply_lexicon("", {"TAO": "[T AW1]"}) == ""
        assert apply_lexicon("Hello TAO!", None) == "Hello TAO!"
        assert apply_lexicon("Hello TAO!", {}) == "Hello TAO!"
        assert apply_lexicon("Hello TAO!", ()) == "Hello TAO!"

    def test_acronyms_and_brand_names(self) -> None:
        lexicon = {
            "TAO": "[T AW1]",
            "CAP": "C A P",
            "PostgreSQL": "Postgres",
            "kubectl": "kube control",
        }
        text = "At Meta, TAO and CAP complement PostgreSQL deployments managed via kubectl."
        expected = (
            "At Meta, [T AW1] and C A P complement Postgres deployments managed via kube control."
        )
        assert apply_lexicon(text, lexicon) == expected

    def test_accepts_sequence_of_pairs(self) -> None:
        lexicon = (("TAO", "[T AW1]"), ("CAP", "C A P"))
        assert apply_lexicon("TAO satisfies CAP?", lexicon) == "[T AW1] satisfies C A P?"

    def test_punctuation_and_symbol_terms_match_cleanly(self) -> None:
        lexicon = {
            "C++": "C plus plus",
            "200+": "over two hundred",
            ".NET": "dot net",
        }
        text = "We run 200+ C++ and .NET services, not 1200+ ABC++ or .NETFramework."
        expected = (
            "We run over two hundred C plus plus and dot net services, "
            "not 1200+ ABC++ or .NETFramework."
        )
        assert apply_lexicon(text, lexicon) == expected

    def test_longest_match_first_beats_prefix_terms(self) -> None:
        lexicon = {
            "MySQL": "my sequel",
            "MySQL Server": "my sequel server",
        }
        text = "We migrated from MySQL to MySQL Server and back to MySQL."
        expected = "We migrated from my sequel to my sequel server and back to my sequel."
        assert apply_lexicon(text, lexicon) == expected

    def test_single_pass_non_recursive_replacement(self) -> None:
        lexicon = {"A": "B", "B": "C"}
        assert apply_lexicon("A then B then A", lexicon) == "B then C then B"

        # Replacement text containing another lexicon key is never re-matched.
        nested_lexicon = {
            "TAO": "[T AW1]",
            "T": "tee",
            "AW1": "aw-one",
            "PostgreSQL": "Postgres",
            "Postgres": "P G",
        }
        assert apply_lexicon("TAO on PostgreSQL", nested_lexicon) == "[T AW1] on Postgres"

    def test_strictly_preserves_existing_bracket_spans(self) -> None:
        lexicon = {
            "B": "bee",
            "EY1": "ay-one",
            "S": "ess",
            "laughter": "ha ha",
            "T": "tee",
            "AW1": "aw",
            "TAO": "[T AW1]",
            "CAP": "C A P",
        }
        text = "[laughter] TAO uses [B EY1 S] and [T AW1] while CAP [TAO] stays intact."
        expected = "[laughter] [T AW1] uses [B EY1 S] and [T AW1] while C A P [TAO] stays intact."
        assert apply_lexicon(text, lexicon) == expected

    def test_adjacent_to_brackets_and_possessives(self) -> None:
        lexicon = {"TAO": "[T AW1]", "CAP": "C A P"}
        text = "[laughter]TAO's design[sigh] and CAP[confirmation-en]"
        expected = "[laughter][T AW1]'s design[sigh] and C A P[confirmation-en]"
        assert apply_lexicon(text, lexicon) == expected

    def test_case_sensitivity_and_word_boundaries(self) -> None:
        lexicon = {"CAP": "C A P"}
        text = "The CAP theorem is not about wearing a cap or being capable or unCAPable."
        expected = "The C A P theorem is not about wearing a cap or being capable or unCAPable."
        assert apply_lexicon(text, lexicon) == expected

    def test_regex_metacharacters_and_backreferences_are_safe(self) -> None:
        lexicon = {
            "a.b": r"\1 literal",
            "$100+": "over one hundred dollars",
        }
        assert apply_lexicon("a.b != axb and $100+", lexicon) == (
            r"\1 literal != axb and over one hundred dollars"
        )

    def test_unicode_word_boundaries(self) -> None:
        lexicon = {"Café": "ka fay"}
        assert apply_lexicon("Café au lait, not Caféteria", lexicon) == (
            "ka fay au lait, not Caféteria"
        )

    def test_non_string_text_raises_configuration_error(self) -> None:
        with pytest.raises(ConfigurationError, match="expected a string"):
            apply_lexicon(123, {"TAO": "[T AW1]"})  # type: ignore[arg-type]


def test_module_all_exports() -> None:
    assert set(lexicon_mod.__all__) == {
        "apply_lexicon",
        "load_lexicon_file",
        "merge_lexicons",
        "normalize_lexicon",
    }
