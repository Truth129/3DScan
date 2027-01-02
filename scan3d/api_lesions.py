"""Find a described lesion: what can be searched, a case's searches, a candidate as a draft, and verdicts."""

from fastapi.responses import JSONResponse

from .api_models import LesionDraft, LesionSearch, LesionVerdict
from .store import public_job

_ROUTE = "/api/cases/{case_id}/lesion-searches"


def add_routes(app, service):
    # Imported in each route, so starting the app loads no imaging stack.
    @app.get("/api/cases/{case_id}/revisions/{revision_id}/lesion-sources")
    def lesion_sources(case_id: str, revision_id: str):
        from . import lesion_search

        return lesion_search.sources(service, case_id, revision_id)

    @app.get("/api/cases/{case_id}/revisions/{revision_id}/lesion-candidates")
    def lesion_candidates(case_id: str, revision_id: str, structure_id: str):
        from . import candidate_scores

        return candidate_scores.listed(service, case_id, revision_id, structure_id)

    @app.post(_ROUTE)
    def start_lesion_search(case_id: str, body: LesionSearch):
        from . import lesion_search

        record, job = lesion_search.start(service, case_id, body.revision_id, body.text, body.sources, body.anatomy, body.inference_path)
        return {"search": lesion_search.read(service, case_id, record["id"]), "job": public_job(job)}

    @app.get(_ROUTE)
    def lesion_searches(case_id: str):
        from . import lesion_search

        return lesion_search.searches(service, case_id)

    @app.get("/api/cases/{case_id}/lesion-searches.json")
    def export_lesion_searches(case_id: str):
        from . import lesion_search

        name = f"Scan3D-{case_id[:8]}-lesion-searches.json"
        return JSONResponse(lesion_search.export(service, case_id), headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.get(_ROUTE + "/{search_id}")
    def read_lesion_search(case_id: str, search_id: str):
        from . import lesion_search

        return lesion_search.read(service, case_id, search_id)

    @app.put(_ROUTE + "/{search_id}/verdict")
    def judge_lesion_search(case_id: str, search_id: str, body: LesionVerdict):
        from . import lesion_search

        return lesion_search.judge(service, case_id, search_id, body.outcome, body.rank, body.point_ras)

    @app.post(_ROUTE + "/{search_id}/candidates/{rank}/draft")
    def draft_lesion_candidate(case_id: str, search_id: str, rank: int, body: LesionDraft):
        from . import lesion_search
        from .review import public_review

        return {**public_review(lesion_search.open_draft(service, case_id, search_id, rank, body.revision_id, body.method)), "started_by": None}
