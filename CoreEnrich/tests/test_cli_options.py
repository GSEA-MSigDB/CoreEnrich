"""CLI names for temperature and NES filter mode."""

from coreenrich.runtime import build_argument_parser
from coreenrich.self_assess import build_parser


def test_temperature_is_canonical_and_temp_remains_a_deprecated_alias():
    parser = build_argument_parser()
    canonical = parser.parse_args(["--temperature", "0.2"])
    alias = parser.parse_args(["--temp", "0.3"])
    default = parser.parse_args([])
    assert canonical.temp == 0.2
    assert alias.temp == 0.3
    assert default.temp == 0.01
    help_text = parser.format_help()
    assert "--temperature" in help_text
    assert "deprecated" in help_text


def test_nes_mode_accepts_publication_hyphen_and_underscore():
    parser = build_argument_parser()
    hyphen = parser.parse_args(["--nes-mode", "percentile"])
    underscore = parser.parse_args(["--nes_mode", "value"])
    default = parser.parse_args([])
    assert hyphen.nes_mode == "percentile"
    assert underscore.nes_mode == "value"
    assert default.nes_mode == "percentile"
    assert "--nes-mode" in parser.format_help()


def test_self_assess_temperature_alias():
    parser = build_parser()
    params = parser.parse_args(
        ["--results", "report.json", "--temperature", "0.4"]
    )
    alias = parser.parse_args(["--results", "report.json", "--temp", "0.5"])
    assert params.temp == 0.4
    assert alias.temp == 0.5
