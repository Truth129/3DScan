"""Findings by organ: whether an image can be scored, its runs, one run's list, and a finding as a draft."""

from .api_models import LesionDraft
from .store import public_job

_START = "/api/cases/{case_id}/revisions/{revision_id}/disease-findings"
_RUN = "/api/cases/{case_id}/disease-findings/{run_id}"


def add_routes(app, service):
    # Imported in each route, so starting the app loads no imaging stack.
    @app.get(_START)
    def disease_findings_overview(case_id: str, revision_id: str):
        from . import disease_findings

        return disease_findings.overview(service, case_id, revision_id)

    @app.post(_START)
    def start_disease_findings(case_id: str, revision_id: str):
        from . import disease_findings

        return public_job(disease_findings.start(service, case_id, revision_id))

    # Not {job_id}: the access rules give that parameter the job rule, never the case rule.
    @app.get(_RUN)
    def read_disease_findings(case_id: str, run_id: str):
        from . import disease_findings

        return disease_findings.read(service, case_id, run_id)

    @app.post(_RUN + "/findings/{rank}/draft")
    def draft_disease_finding(case_id: str, run_id: str, rank: int, body: LesionDraft):
        from . import disease_findings
        from .review import public_review

        return {**public_review(disease_findings.open_draft(service, case_id, run_id, rank, body.revision_id, body.method)), "started_by": None}
