import pytest

NOTE = (
    "Chief Complaint:\nchest pain\nHistory of Present Illness:\n"
    + "x" * 3000
    + "\nBrief Hospital Course:\nstable\nDischarge Medications:\naspirin\n"
    "Discharge Diagnosis:\nNSTEMI\nDischarge Instructions:\nrest\n"
)


class TestNoteText:
    def test_should_return_first_chars_in_head_mode(self, mimic_builder):
        assert mimic_builder.note_text(NOTE, "head", 2048) == NOTE[:2048]

    def test_should_stop_before_first_outcome_section_in_cut_mode(self, mimic_builder):
        out = mimic_builder.note_text(NOTE, "cut", 2048)
        assert out == NOTE[: NOTE.index("Discharge Medications:")]
        assert "Brief Hospital Course" in out
        assert "NSTEMI" not in out and "aspirin" not in out

    def test_should_match_outcome_headers_case_insensitively(self, mimic_builder):
        text = "HPI: cough\nDISCHARGE DIAGNOSES: pneumonia"
        assert mimic_builder.note_text(text, "cut", 10) == "HPI: cough\n"

    def test_should_keep_whole_note_without_outcome_section_in_cut_mode(
        self, mimic_builder
    ):
        text = "HPI: cough\nBrief Hospital Course: improved"
        assert mimic_builder.note_text(text, "cut", 10) == text

    def test_should_ignore_max_chars_outside_head_mode(self, mimic_builder):
        assert len(mimic_builder.note_text(NOTE, "cut", 10)) > 3000
        assert mimic_builder.note_text(NOTE, "full", 10) == NOTE

    def test_should_keep_outcome_sections_in_full_mode(self, mimic_builder):
        assert "NSTEMI" in mimic_builder.note_text(NOTE, "full", 2048)

    def test_should_make_head_a_prefix_of_full(self, mimic_builder):
        assert mimic_builder.note_text(NOTE, "full", 2048).startswith(
            mimic_builder.note_text(NOTE, "head", 2048)
        )

    def test_should_reject_unknown_mode(self, mimic_builder):
        with pytest.raises(ValueError):
            mimic_builder.note_text(NOTE, "tail", 2048)
