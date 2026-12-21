import pandas as pd


def _diag(rows):
    return pd.DataFrame(rows, columns=["hadm_id", "icd_code", "icd_version"])


class TestTopCodesAnyPosition:
    def test_should_rank_codes_at_any_position_once_per_admission(self, mimic_builder):
        d = _diag(
            [
                (1, "I10", 10),
                (1, "I10", 10),
                (1, "A419", 10),
                (2, "I10", 10),
                (3, "E785", 10),
            ]
        )
        top, _ = mimic_builder.top_codes_any_position(d, {1, 2, 3}, 1)
        assert list(top.index) == ["I10"] and top["I10"] == 2

    def test_should_keep_admissions_with_any_top_code_even_if_not_primary(
        self, mimic_builder
    ):
        d = _diag([(1, "A419", 10), (1, "I10", 10), (2, "I10", 10), (3, "Z999", 10)])
        _, keep = mimic_builder.top_codes_any_position(d, {1, 2, 3}, 1)
        assert keep == {1, 2}

    def test_should_ignore_icd9_and_admissions_outside_the_candidate_set(
        self, mimic_builder
    ):
        d = _diag(
            [
                (1, "4019", 9),
                (1, "4019", 9),
                (2, "I10", 10),
                (9, "E785", 10),
                (9, "E785", 10),
            ]
        )
        top, keep = mimic_builder.top_codes_any_position(d, {1, 2}, 5)
        assert list(top.index) == ["I10"] and keep == {2}
