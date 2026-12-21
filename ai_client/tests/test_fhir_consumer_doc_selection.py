import base64

from ai_client import fhir_consumer as fc


def _doc(doc_id, subj, loinc, text):
    return {
        "resourceType": "DocumentReference",
        "id": doc_id,
        "subject": {"reference": subj},
        "type": {"coding": [{"system": "http://loinc.org", "code": loinc}]},
        "content": [
            {
                "attachment": {
                    "contentType": "text/plain",
                    "data": base64.b64encode(text.encode()).decode(),
                }
            }
        ],
    }


def _run(monkeypatch, docs):
    monkeypatch.setattr(fc, "_iter_bundle_entries", lambda sess, endpoint, params: docs)
    return fc.get_document_references("http://fhir.test/fhir", session=object())


class TestDocumentSelection:
    def test_should_prefer_progress_note_when_discharge_summary_comes_first(
        self, monkeypatch
    ):
        docs = [
            _doc("ds", "Patient/1", "18842-5", "summary with Discharge Diagnosis: X"),
            _doc("pn", "Patient/1", "11506-3", "progress note"),
        ]
        assert _run(monkeypatch, docs)["Patient/1"] == ("pn", "progress note")

    def test_should_keep_progress_note_when_it_comes_first(self, monkeypatch):
        docs = [
            _doc("pn", "Patient/1", "11506-3", "progress note"),
            _doc("ds", "Patient/1", "18842-5", "summary"),
        ]
        assert _run(monkeypatch, docs)["Patient/1"] == ("pn", "progress note")

    def test_should_fall_back_to_first_document_without_progress_note(
        self, monkeypatch
    ):
        docs = [
            _doc("a", "Patient/1", "18842-5", "first"),
            _doc("b", "Patient/1", "18842-5", "second"),
        ]
        assert _run(monkeypatch, docs)["Patient/1"] == ("a", "first")

    def test_should_select_per_patient(self, monkeypatch):
        docs = [
            _doc("ds2", "Patient/2", "18842-5", "s2"),
            _doc("pn1", "Patient/1", "11506-3", "p1"),
            _doc("pn2", "Patient/2", "11506-3", "p2"),
        ]
        out = _run(monkeypatch, docs)
        assert out["Patient/1"][0] == "pn1" and out["Patient/2"][0] == "pn2"


class TestClinicalTextFilter:
    NOTE = (
        "Chief Complaint: chest pain. History of Present Illness: the patient presents with pain and denies fever. "
        * 30
    )

    def test_should_accept_long_note_with_results_section_after_opening(self):
        assert fc._is_clinical_text(
            self.NOTE[:2100] + "\nPertinent Results:\nCULTURE negative"
        )

    def test_should_still_reject_lab_report_text(self):
        assert not fc._is_clinical_text(
            "BLOOD CULTURE RESULTS: ORGANISM E. COLI, SENSITIVITY panel attached for review"
        )

    def test_should_judge_long_note_like_its_head(self):
        long = self.NOTE[:1000] + " RESULTS: pending " + self.NOTE[:3000]
        assert fc._is_clinical_text(long) == fc._is_clinical_text(long[:2048])
